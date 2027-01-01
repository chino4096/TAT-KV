"""Recomputes the results in README.md from the raw records in this folder. Needs only Python (3.9 or newer).

    python receipts/verify.py            compares README.md with the records; exit code 0 if everything agrees
    python receipts/verify.py --write    writes the recomputed parts into README.md (the marked ones; other numbers in the text are only compared)

Every short free answer is scored again from its text. These are stored values, which are checked for completeness and counted, but not
derived again: teacher-forced results (all_tokens_first), the remarks about the pages and the evidence, the labels in rescoring.json, the
remark `repeating`, the facts found in the explanations, the key points marked by the judges, and the passed tests of the code.

The speed tests are in speed_test.py, the check of the published build in release.py, the smaller tests in other_tests.py,
the run on an NVIDIA card in nvidia.py, the message given twice in twice.py, and the questions about a text as a whole in whole_text.py.
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mark  # noqa: E402
import nvidia  # noqa: E402
import other_tests  # noqa: E402
import release  # noqa: E402
import speed_test  # noqa: E402
import twice  # noqa: E402
import whole_text  # noqa: E402
from stats import GIB, HERE, OWN_BUILD, TOKEN_BYTES, clock, holm, interval, load, paired_interval, row, share, sign_test, two_sided  # noqa: E402

README = HERE.parent / 'README.md'
LENGTHS = (126976, 258048, 524288, 1048576)
WINDOW, POOL, SCAFFOLD = 64, 512, 60    # pages in VRAM: the last ones, the slots, the slots that never change
FAR = ('second_half', 'first_half')     # the answer is far back in the text
OPENED = {524288: ('524288-open', '524288-open-strict'), 1048576: ('1048576-open', '1048576-open-oracle')}     # runs on a saved session; timings come from the first one
MEETINGS = re.compile(r'\d{9}X\d{11}(, \d{9}X\d{11})?')
SETS = {'second_half': 79, 'first_half': 119, 'recent_1048576': 24, 'recent_524288': 24, 'two_places_524288': 12, 'selected': 53}
PLACES = {'second_half': (8192, 16320), 'first_half': (0, 8128), 'recent_1048576': (16320, 16384), 'recent_524288': (8128, 8192),
          'two_places_524288': (0, 8128), 'selected': (0, 1920)}          # first page allowed, first page not allowed (64 tokens each)
ASKED = {524288: ('first_half', 'recent_524288', 'two_places_524288'), 1048576: ('second_half', 'first_half', 'recent_1048576', 'selected')}
FREE = {524288: ('examples', 'fewer_places'), 1048576: ('examples', 'chat', 'nothing', 'evidence_only')}   # prompts with free answers
JUDGED = {1048576: (FAR, ('examples', 'chat')), 524288: (('first_half',), ('examples',))}
LABELS = ('correct', 'borderline', 'wrong')
STRICT = {'fetch': ('126976-strict', '258048-strict', '524288-strict', '1048576-strict'),
          'no fetch': ('126976-strict-nothing-fetched', '258048-strict-nothing-fetched', '524288-strict-nothing-fetched'),
          'no compression': ('524288-strict-no-squeeze',)}
RAG = ('rag_8', 'rag_3', 'evidence_text', 'rag_64_two_shot', 'rag_8_two_shot', 'rag_3_two_shot', 'evidence_text_two_shot', 'no_text_two_shot')
STOPS = ('stop_string', 'eog', 'max_new')
REREAD = {'runs/1048576-reread.json': {'kv_and_text_3': (*FAR, 'selected', 'recent_1048576'), 'text_3_only': (*FAR, 'selected')},
          'runs/1048576-reread-chat.json': {'kv_and_text_8_chat': (*FAR, 'selected', 'recent_1048576')}}
CUTOFF_FAR, CUTOFF_NEAR, CUTOFF_P = 159, 20, 0.05       # fixed before the run at 1,048,576 tokens


class Records:
    """All records. `problems` lists everything that is missing, listed twice, unknown or scored differently."""

    def __init__(self) -> None:
        self.problems = []
        self.questions = self.unique('questions.json', 'questions', lambda q: q['id'])
        for name, n in SETS.items():
            if len(self.ids(name)) != n:
                self.problems.append('questions.json: %d questions in the set %s, not %d' % (len(self.ids(name)), name, n))
        for i, q in self.questions.items():
            low, high = PLACES.get(q['set'], (0, 0))
            if any(not isinstance(q.get(k), str) or not q[k].strip() for k in ('id', 'question', 'expected', 'meeting')) or not q['pages'] \
                    or any(type(p) is not int or not low <= p < high for p in q['pages']) or q['pages'] != sorted(set(q['pages'])) \
                    or not MEETINGS.fullmatch(q['meeting']):
                self.problems.append('questions.json: a text is missing, or the pages or the meeting do not fit: %s' % i)
        self.read = {n: load('runs/%d-read.json' % n) for n in LENGTHS}
        self.opened = {n: [load('runs/%s.json' % name) for name in names] for n, names in OPENED.items()}
        self.full = load('runs/126976-full-kv.json')
        self.check_runs()
        self.answers = {n: self.check_answers(n) for n in ASKED}
        self.strict = {name: self.check_strict('runs/%s.json' % name) for names in STRICT.values() for name in names}
        for i, r in self.strict['1048576-strict'].items():      # these 53 results are stored in two files
            if r['all_tokens_first'] != self.answers[1048576].get((i, 'strict'), {}).get('all_tokens_first'):
                self.problems.append('runs/1048576-strict.json: another result than in 1048576-answers.json: %s' % i)
        self.judged = self.check_labels()
        self.rag, self.reread = self.check_rag(), {k: x for name in REREAD for k, x in self.check_reread(name).items()}
        speed_test.check(self)
        release.check(self)
        other_tests.check(self)
        nvidia.check(self)
        twice.check(self)
        whole_text.check(self)

    def ids(self, *sets: str) -> list:
        return [i for i, q in self.questions.items() if q['set'] in sets]

    def unique(self, name: str, rows: str, key) -> dict:
        table = {}
        for r in load(name)[rows]:
            if key(r) in table:
                self.problems.append('%s: listed twice: %s' % (name, key(r)))
            table[key(r)] = r
        return table

    def same(self, name: str, found, wanted) -> None:
        odd = set(found) ^ set(wanted)
        if odd:
            self.problems.append('%s: %d entries missing or unknown, for example %s' % (name, len(odd), min(odd, key=str)))

    def runs(self, n: int) -> list:
        """The engine reports of all runs with this length, without the baseline."""
        return [self.read[n], *self.opened.get(n, ())]

    def check_source(self, name: str, runs: list = None) -> None:
        """The answers of a file must come from runs whose engine report is here too."""
        n = int(name.split('/')[1].split('-')[0])
        reports = {(j['engine_report'].get('ask') or {}).get('ask_json_sha256') for j in runs or self.runs(n)}
        source = {s['sha256'] for s in load(name)['source']}
        if not source or not source <= reports:
            self.problems.append('%s: the answers do not belong to an engine report in this folder' % name)

    def check_runs(self) -> None:
        for j in (self.full, *(j for n in LENGTHS for j in self.runs(n))):
            e = j['engine_report']
            if e['kv_bytes'] != e['args']['ctx_actual'] * TOKEN_BYTES:
                self.problems.append('%d: the KV cache in VRAM has another size than its cells need' % e['args']['prefix'])
            if e['dll_manifest_sha256'] != OWN_BUILD:
                self.problems.append('%d: a run with the settings of v0.1 used another build of llama.cpp than described' % e['args']['prefix'])
        for n in LENGTHS:
            e = self.read[n]['engine_report']
            if e['args']['prefix'] != n or abs(n / e['read_seconds'] - e['words_per_second']) > 0.01:
                self.problems.append('%d: length or throughput does not fit the record' % n)
            if (e['args']['window_pages'], e['args']['pool_pages']) != (WINDOW, POOL):
                self.problems.append('%d: other page slots than described' % n)
        for n, j in ((n, j) for n, runs in self.opened.items() for j in runs):
            saved, opened = (x['engine_report']['shelf_sha256'] for x in (self.read[n], j))
            if saved != opened or not isinstance(saved, str) or not re.fullmatch('[0-9a-f]{64}', saved):
                self.problems.append('%d: the reopened pages are not the saved ones' % n)
            if j['engine_report']['args']['prefix'] != n:
                self.problems.append('%d: the wrong session was opened' % n)
        if self.full['engine_report']['args']['pool_pages'] * 64 + 4096 < 126976:
            self.problems.append('the full KV cache was not in VRAM as a whole')

    def check_answers(self, n: int) -> dict:
        name = 'runs/%d-answers.json' % n
        self.check_source(name)
        table = self.unique(name, 'answers', lambda r: (r['question'], r['form']))
        self.same(name, table, {(i, form) for i in self.ids(*ASKED[n]) for form in (*FREE[n], 'strict')})
        for (i, form), r in table.items():
            if i not in self.questions:
                continue
            if form == 'strict':
                good = type(r.get('all_tokens_first')) is bool
            else:
                text, n_tokens = r.get('text'), r.get('n_generated')
                good = isinstance(text, str) and type(n_tokens) is int and type(r.get('answer_pages_fetched')) is bool \
                    and r.get('right') is bool(mark.right(mark.first_line(text), self.questions[i]['expected'])) \
                    and text.endswith('\n') == (r.get('stop_reason') == 'stop_string') \
                    and (n_tokens == 1 or 0.5 <= len(text) / n_tokens <= 4)       # an empty answer has one token
            if not good:
                self.problems.append('%s: no usable answer, or scored differently: %s %s' % (name, i, form))
        return table

    def check_strict(self, name: str) -> dict:
        self.check_source(name)
        table = self.unique(name, 'answers', lambda r: r['question'])
        self.same(name, table, self.ids('selected'))
        if any(type(r.get('all_tokens_first')) is not bool for r in table.values()):
            self.problems.append('%s: an answer without a result' % name)
        return table

    def check_rag(self) -> dict:
        """Answers of an unmodified llama-server that reads only the retrieved text."""
        name = 'runs/1048576-rag.json'
        table = self.unique(name, 'answers', lambda r: (r['question'], r['form']))
        self.same(name, table, {(i, form) for i in self.ids(*FAR, 'selected') for form in RAG})
        for (i, form), r in table.items():
            text, n_tokens, stop = r.get('text'), r.get('n_generated'), r.get('stop_type')
            good = i in self.questions and isinstance(text, str) and '\n' not in text and type(n_tokens) is int and 1 <= n_tokens <= 32 \
                and stop in ('eos', 'word', 'limit') and (stop != 'limit' or n_tokens == 32) and (text == '') == (n_tokens == 1) and type(r.get('evidence_in_prompt')) is bool and r.get('prompt_ms', 0) > 0 \
                and r.get('right') is bool(mark.right(mark.first_line(text), self.questions[i]['expected'])) \
                and (n_tokens == 1 or 0.5 <= len(text) / (n_tokens - (stop != 'limit')) <= 10)     # the last token ends the answer; "JavaScript" is one token
            if not good:
                self.problems.append('%s: no usable answer, or scored differently: %s %s' % (name, i, form))
        return table

    def check_reread(self, name: str) -> dict:
        """Answers of the experiments that put retrieved text after the saved context."""
        table = self.unique(name, 'answers', lambda r: (r['question'], r['form']))
        self.same(name, table, {(i, form) for form, sets in REREAD[name].items() for i in self.ids(*sets)})
        for (i, form), r in table.items():
            text, n_tokens, stop = r.get('text'), r.get('n_generated'), r.get('stop_reason')
            good = i in self.questions and isinstance(text, str) and type(n_tokens) is int and 1 <= n_tokens <= 32 \
                and stop in STOPS and (stop != 'max_new' or n_tokens == 32) and text.endswith('\n') == (stop == 'stop_string') \
                and type(r.get('answer_pages_fetched')) is bool and (n_tokens == 1 or 0.5 <= len(text) / n_tokens <= 10) \
                and r.get('right') is bool(mark.right(mark.first_line(text), self.questions[i]['expected']))
            if not good:
                self.problems.append('%s: no usable answer, or scored differently: %s %s' % (name, i, form))
        return table

    def check_labels(self) -> dict:
        name = 'rescoring.json'
        table = self.unique(name, 'answers', lambda r: (r['tokens'], r['question']))
        self.same(name, table, {(n, i) for n, (sets, _) in JUDGED.items() for i in self.ids(*sets)})
        for (n, i), r in table.items():
            if any(r.get(form) not in LABELS for form in JUDGED.get(n, ((), ()))[1]):
                self.problems.append('%s: an unknown label: %d %s' % (name, n, i))
        return table

    def pick(self, n: int, form: str, *sets: str) -> list:
        return [self.answers[n][i, form] for i in self.ids(*sets)]

    def count(self, n: int, form: str, *sets: str) -> tuple:
        rows = self.pick(n, form, *sets)
        return sum(r['right'] for r in rows), len(rows)


def measure() -> tuple:
    """(numbers for the charts, generated parts of README.md, problems). The part 'sentences' is a list of phrases that the text must contain."""
    r = Records()
    if r.problems:
        return {}, {}, r.problems
    problems = r.problems
    engine = {n: r.read[n]['engine_report'] for n in LENGTHS}

    def peak(n: int) -> float:                   # the highest value while reading or answering
        return max(j['measured_by_launcher']['local_vram_peak_gib'] for j in r.runs(n))

    full_peak = r.full['measured_by_launcher']['local_vram_peak_gib']
    full_kv = {n: full_peak + max(0, n - 126976) * TOKEN_BYTES / GIB for n in LENGTHS}
    start = {n: j['measured_by_launcher']['elapsed_seconds'] - j['questions']['seconds'] for n, (j, _) in r.opened.items()}
    saved = {n: sum(j['engine_report']['session']['file_sizes'].values()) / GIB for n, (j, _) in r.opened.items()}
    mean, first, decode, longer, rollback, asked = {}, {}, {}, {}, {}, {}
    for n in ASKED:
        rows = r.pick(n, 'examples', *(s for s in ASKED[n] if s != 'two_places_524288'))
        asked[n] = len(rows)
        mean[n] = sum(x['seconds']['total'] for x in rows) / len(rows)
        first[n] = sum(x['first_word_seconds'] for x in rows) / len(rows)
        rollback[n] = sum(x['restore_seconds'] for x in rows) / len(rows)
        rates = [(x['n_generated'] - 1) / (x['seconds']['total'] - x['first_word_seconds']) for x in rows if x['n_generated'] >= 9]
        decode[n], longer[n] = sum(rates) / len(rates), len(rates)      # answers of 9 to 32 tokens; shorter ones say little about speed

    half, whole, new = 524288, 1048576, ('first_half',)
    held, far, nothing = r.count(half, 'examples', *new), r.count(whole, 'examples', *FAR), r.count(whole, 'nothing', *FAR)
    near = r.count(whole, 'examples', 'recent_1048576')
    heading = row('Context length (tokens)', ['%s' % format(n, ',') for n in LENGTHS])
    results = [
        heading,
        '|---|---:|---:|---:|---:|',
        row('**Peak VRAM** (process, weights included)', ['**%.2f GiB**' % peak(n) for n in LENGTHS]),
        row('KV in VRAM', ['%.2f GiB' % (engine[n]['kv_bytes'] / GIB) for n in LENGTHS]),
        row('KV offloaded to RAM/SSD', ['%.1f GiB' % (engine[n]['shelf_bytes'] / GIB) for n in LENGTHS]),
        row('Baseline: peak VRAM with the full KV in VRAM', ['%.1f GiB' % full_kv[126976]] + ['*%.1f GiB*' % full_kv[n] for n in LENGTHS[1:]]),
        row('Prefill time, once per context (min:s)', [clock(engine[n]['read_seconds']) for n in LENGTHS]),
        row('Prefill throughput', ['%.0f tok/s' % (n / engine[n]['read_seconds']) for n in LENGTHS]),
        row('Saved session on the SSD', ['–', '–'] + ['%.1f GiB' % saved[n] for n in ASKED]),
        row('Start with a saved session (model load included)', ['–', '–'] + ['%.0f s' % start[n] for n in ASKED]),
        row('TTFT per query, mean', ['–', '–'] + ['%.2f s' % first[n] for n in ASKED]),
        row('Decode throughput (answers of 9 tokens or more)', ['–', '–'] + ['%.0f tok/s' % decode[n] for n in ASKED]),
        row('Engine time per short query, mean', ['–', '–'] + ['%.2f s' % mean[n] for n in ASKED]),
        row('State rollback after each query, mean', ['–', '–'] + ['%.2f s' % rollback[n] for n in ASKED]),
        row('**Far-context QA accuracy** (two-shot prompt)', ['–', '–', '**%s**' % share(*held), '**%s**' % share(*far)]),
        row('Same questions, KV fetch disabled', ['–', '–', '–', share(*nothing)]),
    ]

    def score(name: str) -> str:
        return '%d/53' % sum(x['all_tokens_first'] for x in r.strict[name].values())

    lengths = [
        heading,
        '|---|---:|---:|---:|---:|',
        row('KV fetch enabled', [score(name) for name in STRICT['fetch']]),
        row('KV fetch disabled', [score(name) for name in STRICT['no fetch']] + ['–']),
        row('KV fetch enabled, no RoPE distance compression', ['–', '–', score(*STRICT['no compression']), '–']),
    ]

    more, less, p = sign_test(r.pick(whole, 'examples', *FAR), r.pick(whole, 'nothing', *FAR))
    if far[0] < CUTOFF_FAR or near[0] < CUTOFF_NEAR or p >= CUTOFF_P:
        problems.append('a pre-registered cutoff was not met')
    cutoffs = [
        '| Pre-registered cutoff at 1,048,576 tokens | Needed | Measured |',
        '|---|---:|---:|',
        row('Far questions, two-shot prompt', ['≥ %d/%d' % (CUTOFF_FAR, far[1]), '%d/%d' % far]),
        row('Near questions, two-shot prompt', ['≥ %d/%d' % (CUTOFF_NEAR, near[1]), '%d/%d' % near]),
        row('Far questions: better than with KV fetch disabled (one-sided sign test)', ['p < %.2f' % CUTOFF_P, '%d vs %d, p = %.0e' % (more, less, p)]),
    ]

    def line(name: str, n: int, form: str, *sets: str) -> str:
        right, count = r.count(n, form, *sets)
        return row(name, [str(count), str(right), '%.0f%%' % (100 * right / count), interval(right, count)])

    def loaded(n: int, *sets: str) -> tuple:
        rows = r.pick(n, 'examples', *sets)
        return sum(x['answer_pages_fetched'] for x in rows), len(rows)

    def missed(n: int, *sets: str) -> tuple:     # wrong although every page with the answer had been fetched
        wrong = [x for x in r.pick(n, 'examples', *sets) if not x['right']]
        return sum(x['answer_pages_fetched'] for x in wrong), len(wrong)

    recent = WINDOW + POOL - SCAFFOLD            # pages at the end of the text that are still in VRAM after the prefill
    stayed = [i for i in r.ids(*FAR) if min(r.questions[i]['pages']) >= whole // 64 - recent]

    def apart(form: str) -> tuple:               # (right among those questions, share of the others)
        kept = sum(r.answers[whole][i, form]['right'] for i in stayed)
        right, n = r.count(whole, form, *FAR)
        return kept, share(right - kept, n - len(stayed))

    details = [
        '| Question set and prompt | n | Correct | Accuracy | 95% CI |',
        '|---|---:|---:|---:|---:|',
        '| **1,048,576 tokens** | | | | |',
        line('Far, all (primary, pre-registered)', whole, 'examples', *FAR),
        line('– held-out: second half of the context, first use', whole, 'examples', 'second_half'),
        line('– re-test: first half, already scored at 524,288', whole, 'examples', 'first_half'),
        line('Far, zero-shot chat template', whole, 'chat', *FAR),
        line('Far, KV fetch disabled', whole, 'nothing', *FAR),
        line('Far, oracle pages only (upper reference, not usable in practice)', whole, 'evidence_only', *FAR),
        line('Near (last 4,096 tokens)', whole, 'examples', 'recent_1048576'),
        '| **524,288 tokens** | | | | |',
        line('Far, held-out', half, 'examples', *new),
        line('Near (last 4,096 tokens)', half, 'examples', 'recent_524288'),
        line('Two-hop (evidence in two places)', half, 'examples', 'two_places_524288'),
        '',
        '- **Retrieval:** all evidence pages were loaded for %d of %d far questions at 524,288 tokens, and for %d of %d at 1,048,576 tokens.' % (
            *loaded(half, *new), *loaded(whole, *FAR)),
        '- **Fewer pages:** `fewer_places` in the receipts (8 passages of several pages, found with attention heads of the model and BM25 together) scored %s on the far questions at 524,288 tokens with %.0f instead of %.0f pages per question. The front end uses BM25 only.' % (
            share(*r.count(half, 'fewer_places', *new)), *(sum(x['preload_pages_requested'] for x in r.pick(half, form, *new)) / held[1] for form in ('fewer_places', 'examples'))),
        '- **Error analysis:** %d of %d wrong far answers at 524,288 tokens, and %d of %d at 1,048,576 tokens, were given with all evidence pages in VRAM. Why the model missed them is not established.' % (
            *missed(half, *new), *missed(whole, *FAR)),
        '- **"KV fetch disabled" is not an empty cache.** The scaffold and the last %s tokens stay in VRAM: the window of the most recent tokens and, in the slots meant for fetched pages, the pages before it. The evidence of %d far questions lies there, and %s of them were answered without fetching. For the other %d: %s with KV fetch, %s without.' % (
            format(recent * 64, ','), len(stayed), 'all' if apart('nothing')[0] == len(stayed) else apart('nothing')[0], far[1] - len(stayed), apart('examples')[1], apart('nothing')[1]),
        '- The CIs are Wilson intervals and assume independent questions. The %d far questions come from only %d meetings, often several from the same exchange, so treat the CIs as a rough guide.' % (
            far[1], len({r.questions[i]['meeting'] for i in r.ids(*FAR)})),
    ]

    rescoring = [
        '| Two-shot prompt | Automatic score | Judge: correct | Judge: borderline | Judge: wrong |',
        '|---|---|---:|---:|---:|',
    ]
    strictly, leniently, overruled = {}, {}, 0
    for n, (sets, forms) in JUDGED.items():
        for form in forms:
            table = {(right, m): sum(r.answers[n][i, form]['right'] == right and r.judged[n, i][form] == m for i in r.ids(*sets)) for right in (True, False) for m in LABELS}
            overruled += table[True, 'wrong']
            strictly[n, form] = table[True, 'correct'] + table[False, 'correct']
            leniently[n, form] = strictly[n, form] + table[True, 'borderline'] + table[False, 'borderline']
            if form == 'examples':
                for right in (True, False):
                    cells = [table[right, m] for m in LABELS]
                    rescoring.append(row(format(n, ',') + ' tokens', ['%s (%d)' % ('correct' if right else 'wrong', sum(cells))] + [str(c) for c in cells]))
    known = {i for (n, i), x in r.judged.items() if n == whole and 'general_knowledge_may_suffice' in x['flags']}
    without = [r.answers[whole][i, 'examples']['right'] for i in r.ids(*FAR) if i not in known]
    rescoring += [
        '',
        '- Borderline answers all counted as wrong: %s at 1,048,576 tokens and %s at 524,288. All counted as correct: %s and %s.' % (
            share(strictly[whole, 'examples'], far[1]), share(strictly[half, 'examples'], held[1]), share(leniently[whole, 'examples'], far[1]), share(leniently[half, 'examples'], held[1])),
        '- Chat template at 1,048,576 tokens: %s to %s.' % (share(strictly[whole, 'chat'], far[1]), share(leniently[whole, 'chat'], far[1])),
        '- The judge flagged %d of the %d questions as possibly answerable from general knowledge. With KV fetch disabled, the model got %d of these right. Without them, the main result is %s.' % (
            len(known), far[1], sum(r.answers[whole][i, 'nothing']['right'] for i in known), share(sum(without), len(without))),
    ]
    kv = {form: r.pick(whole, form, *FAR) for form in ('examples', 'chat')}
    ids, chosen = r.ids(*FAR), r.ids('selected')
    rag = {form: [r.rag[i, form] for i in ids] for form in RAG}
    both = {form: [r.reread[i, form] for i in ids] for forms in REREAD.values() for form in forms}
    added = two_sided(both['kv_and_text_8_chat'], rag['rag_8'])

    def compared(name: str, rows: list, others: list, first_token: float) -> str:
        right = sum(x['right'] for x in rows)
        return row(name, [format(round(sum(x['n_prompt'] for x in rows) / len(rows)), ','), '%.2f s' % first_token, '%d/%d (%.0f%%)' % (right, len(rows), 100 * right / len(rows)),
                          interval(right, len(rows)), '%d/%d' % (sum(x['right'] for x in others), len(others))])

    def server(name: str, form: str) -> str:
        return compared(name, rag[form], [r.rag[i, form] for i in chosen], sum(x['prompt_ms'] for x in rag[form]) / len(ids) / 1000)

    def paged(name: str, rows: list, others: list) -> str:
        return compared(name, rows, others, sum(x['first_word_seconds'] for x in rows) / len(rows))

    later = [two_sided(rag[form], kv['examples']) for form in ('rag_8', 'rag_3')]
    earlier = [two_sided(*pair) for pair in ((rag['rag_64_two_shot'], kv['examples']), (rag['rag_8_two_shot'], kv['examples']), (both['kv_and_text_3'], kv['examples']), (both['kv_and_text_3'], both['text_3_only']))]
    p_later, p_earlier = holm([x[2] for x in later]), holm([x[2] for x in earlier])
    if not (p_later[0] < 0.05 <= p_later[1] and p_earlier[0] < 0.05 and p_earlier[3] < 0.05 <= min(p_earlier[1:3]) and added[2] >= 0.05 and later[0][0] > later[0][1] and earlier[0][0] > earlier[0][1] and earlier[3][0] > earlier[3][1]):
        problems.append('the comparison with RAG does not read as described')
    count = lambda rows: sum(x['right'] for x in rows)
    empty = lambda form: sum(not x['text'].strip() for x in rag[form])
    comparison = [
        '| 1,048,576 tokens, the 198 far questions | Prompt tokens per query | Time to first token, mean (without the search) | Correct | 95% CI | 53 selected questions |',
        '|---|---:|---:|---:|---:|---:|',
        paged('**TAT-KV**, KV of 64 windows, two-shot (primary result)', kv['examples'], r.pick(whole, 'examples', 'selected')),
        paged('TAT-KV, KV of 64 windows, chat template', kv['chat'], r.pick(whole, 'chat', 'selected')),
        server('**Plain RAG**, text of 8 windows, chat template', 'rag_8'),
        server('Plain RAG, text of 3 windows, chat template', 'rag_3'),
        server('Plain RAG, text of the same 64 windows, two-shot', 'rag_64_two_shot'),
        server('Plain RAG, text of 8 windows, two-shot (first measurement, see the notes)', 'rag_8_two_shot'),
        server('Text of the evidence pages and up to 2 neighboring pages on each side, chat template (upper reference)', 'evidence_text'),
        paged('TAT-KV, KV of 64 windows and text of 3, two-shot (experiment)', both['kv_and_text_3'], [r.reread[i, 'kv_and_text_3'] for i in chosen]),
        paged('TAT-KV, KV of 64 windows and text of 8, chat template (settings of v0.1, prompt of v0.2)', both['kv_and_text_8_chat'], [r.reread[i, 'kv_and_text_8_chat'] for i in chosen]),
        '',
        '- **8 windows of text beat the paged KV:** %d questions were answered correctly only by RAG, %d only by TAT-KV (two-sided sign test, p = %.4f after Holm correction for 2 comparisons). With 3 windows no difference could be shown (%d vs %d, p = %.2f; difference %+.1f points, 95%% CI %+.1f to %+.1f, not corrected). TAT-KV is the two-shot result here, RAG used the chat template.' % (
            *later[0][:2], p_later[0], *later[1][:2], p_later[1], 100 * (later[1][0] - later[1][1]) / len(ids), *(100 * x for x in paired_interval(*later[1][:2], len(ids)))),
        '- **Adding the same 8 windows of text to the saved context showed no significant advantage over plain RAG.** With the 1M-token session open and the KV of 64 windows fetched, the prompt of plain RAG gave %d of %d, plain RAG alone %d. %d questions were answered correctly only with the session, %d only without it (two-sided sign test, p = %.1f; difference %+.1f points, 95%% CI %+.1f to %+.1f). Mean engine time to first token was %.2f s. The RAG server reported %.2f s of prompt processing. The two runs also differ in the KV type (Q4_0 and F16) and in the program, so this compares the complete setups. It was measured after the RAG results were known.' % (
            count(both['kv_and_text_8_chat']), len(ids), count(rag['rag_8']), *added, 100 * (added[0] - added[1]) / len(ids), *(100 * x for x in paired_interval(*added[:2], len(ids))),
            sum(x['first_word_seconds'] for x in both['kv_and_text_8_chat']) / len(ids), sum(x['prompt_ms'] for x in rag['rag_8']) / len(ids) / 1000),
    ]
    rag_notes = [
        '- **The same 64 windows as text also beat their KV:** %d vs %d (both two-shot), p = %.4f (Holm, 4 comparisons).' % (*earlier[0][:2], p_earlier[0]),
        '- **Finding the pages is not enough.** %d of the %d wrong answers of TAT-KV were given although all evidence pages had been loaded. Given the text of the evidence pages and up to two neighboring pages on each side, the model answered %d of %d with the chat template; given only the KV of the same pages, %d with the two-shot prompt. The cause is not established.' % (
            *missed(whole, *FAR), count(rag['evidence_text']), len(ids), r.count(whole, 'evidence_only', *FAR)[0]),
        '- **With the two-shot prompt, fetched KV helped when it was added to 3 windows of text.** With the session open and the text of 3 windows in front of the question, the model got %d right without fetched KV and %d with it (p = %.2f, Holm). Whether %d is better than the primary result could not be shown (p = %.3f). Plain RAG with 3 windows got %d with the chat template.' % (
            count(both['text_3_only']), count(both['kv_and_text_3']), p_earlier[3], count(both['kv_and_text_3']), p_earlier[2], count(rag['rag_3'])),
        '- **The short RAG prompts were changed and measured again.** The first measurement used the two-shot prompt of TAT-KV: %d of %d correct with 8 windows and %d with 3, but %d and %d of the answers were empty. After that result was known, the prompt was changed to the chat template, and the same questions were measured again: %d and %d correct, %s empty. The wording and the tests were fixed before the second run. RAG with 64 windows was not measured with the chat template.' % (
            count(rag['rag_8_two_shot']), len(ids), count(rag['rag_3_two_shot']), empty('rag_8_two_shot'), empty('rag_3_two_shot'), count(rag['rag_8']), count(rag['rag_3']), (empty('rag_8') + empty('rag_3')) or 'none'),
        '- **The 53 selected questions are development questions; the score on them is not a measure of accuracy.** They were chosen because the model had answered them correctly with the full KV at 126,976 tokens. Their evidence is harder to find with BM25: it is complete in the 8 best windows for %d of them, and in the 64 best for %d. TAT-KV got %d right, RAG with 8 windows %d, and RAG with 64 windows %d.' % (
            *(sum(r.rag[i, form]['evidence_in_prompt'] for i in chosen) for form in ('rag_8', 'rag_64_two_shot')), r.count(whole, 'examples', 'selected')[0], *(sum(r.rag[i, form]['right'] for i in chosen) for form in ('rag_8', 'rag_64_two_shot'))),
    ]
    fast, speed_table, speed_said = speed_test.measure(r)
    built, published, release_said = release.measure(r)
    decode_chart = {'v01': fast['chart']['v01'], 'plain': built['plain_chart'], 'strict': fast['chart']['strict'], 'default': fast['chart']['default']}
    tables, other_said = other_tests.measure(r)
    for other in (nvidia, twice, whole_text):
        for part, new in zip((tables, other_said), other.measure(r)):
            part |= new
    headline = [
        '- **Decode at 1,048,576 tokens: %.0f tok/s** on texts of up to 300 tokens, counted after the first token, with the defaults of v0.2 and the llama.cpp patch of this repository; %.0f tok/s with the defaults and the unmodified release of llama.cpp, %.0f tok/s with the settings of v0.1. The defaults use *relaxed* drafting, which also keeps some tokens that are not the first choice of the model. With strict drafting (greedy decoding) and the patch it was %.0f tok/s' % (fast['default'], built['plain_chart'][0], fast['first_v01'], fast['strict']),
        '- **Far-context QA at 1,048,576 tokens: %s correct** on short questions with evidence in one place, with the defaults of v0.2: fetched KV plus the text of 8 windows. With the fetched KV alone it was %s, or %s with the two-shot prompt of the pre-registered test. With KV fetch disabled, the two-shot prompt gave %s' % (share(fast['far'], len(ids)), share(fast['far_kv'], len(ids)), share(*far), share(*nothing)),
        '- **TTFT %.1f s** with the text of 8 windows, %.1f s with the fetched KV alone (medians; time in the engine, without the search)' % (fast['ttft'], fast['ttft_kv']),
        '- **Peak VRAM: %.2f GiB** while answering with the defaults of v0.2, %.2f GiB for the prefill and with the settings of v0.1 (process, weights included)' % (fast['vram'], peak(whole)),
        '- **Prefill: 1,048,576 tokens in %s s** (%.0f tok/s), saved as a %.1f GiB session that reopens after a restart' % (
            clock(engine[whole]['read_seconds']).replace(':', ' min '), whole / engine[whole]['read_seconds'], saved[whole]),
        '- **Plain RAG gives as many correct answers on these questions, without the prefill: %s**, with the text of the 8 best BM25 windows (about %s tokens, median %.1f s until the first token, without the search). On explanations with several facts and on questions about the text as a whole, plain RAG was better. See [When to use this, and when plain RAG](#when-to-use-this-and-when-plain-rag)' % (
            share(count(rag['rag_8']), len(ids)), format(int(round(sum(x['n_prompt'] for x in rag['rag_8']) / len(ids), -2)), ','), statistics.median(x['prompt_ms'] for x in rag['rag_8']) / 1000),
    ]
    speed = [n / engine[n]['read_seconds'] for n in LENGTHS]
    memory = {n: [j['measured_by_launcher'] for j in r.runs(n)] for n in LENGTHS} | {'baseline': [r.full['measured_by_launcher']]}
    card = {n: max(m['adapter_dedicated_vram_peak_gib'] for m in runs) for n, runs in memory.items()}
    others = [m['adapter_dedicated_vram_peak_gib'] - m['local_vram_peak_gib'] for runs in memory.values() for m in runs]
    other_said['decodechart'] = (
        'Decode at 1,048,576 tokens: %.0f tok/s with the settings of v0.1, %.0f with the defaults of v0.2 and the release package of llama.cpp, %.0f with the patch and strict drafting, %.0f with the patch and the defaults. Far questions right: %.0f, %.0f, %.0f and %.0f%%, plain RAG %.0f%%' % (
            *(a for a, _ in decode_chart.values()), *(100 * b / len(ids) for _, b in decode_chart.values()), 100 * count(rag['rag_8']) / len(ids)))
    answering = r.speed[speed_test.DEFAULT]['engine_report']
    said = {
        'longer': 'Decode throughput is the mean over the answers of 9 to 32 tokens: %d of %d at 524,288 tokens, %d of %d at 1,048,576' % tuple(x for n in ASKED for x in (longer[n], asked[n])),
        'cells': '`tatkv ask` in v0.2: %s cells (%.2f GiB), with a pool of %d pages' % (format(answering['args']['ctx_actual'], ','), answering['kv_bytes'] / GIB, answering['args']['pool_pages']),
        'pagesize': '%.1f GiB of it is offloaded KV pages' % (r.opened[whole][0]['engine_report']['session']['file_sizes']['pages_bin'] / GIB),
        'nofetch': 'only %s of the far questions were answered correctly' % share(*nothing),
        'freely': 'at 1,048,576 tokens, %d of the 53 were answered correctly in free answers with the two-shot prompt, and %d by this count' % (r.count(whole, 'examples', 'selected')[0], sum(x['all_tokens_first'] for x in r.strict[STRICT['fetch'][-1]].values())),
    }
    sentences = [        # numbers in the text around the generated parts
        'Peak VRAM by context length: %.2f to %.2f GiB with TAT-KV (measured), %.1f GiB (measured) to %.1f GiB (calculated) with the full KV in VRAM' % (
            min(map(peak, LENGTHS)), max(map(peak, LENGTHS)), full_kv[126976], full_kv[whole]),
        'the Windows desktop and other programs used another %.1f–%.1f GiB' % (min(others), max(others)),
        'The process also used up to %.2f GiB of shared (host) GPU memory.' % max(m['nonlocal_vram_peak_gib'] for runs in memory.values() for m in runs),
        'the card peaked at %.1f GiB at 126,976 tokens, %.1f GiB in the longer runs and %.1f GiB in the baseline run' % (card[126976], max(card[n] for n in LENGTHS[1:]), card['baseline']),
        'with a page cache of %g GiB (524,288) and %g GiB (1,048,576)' % tuple(r.opened[n][0]['engine_report']['args']['shelf_ram_limit_gib'] for n in ASKED),
        'means over the two-shot answers (%d questions at 524,288 tokens, %d at 1,048,576)' % tuple(asked[n] for n in ASKED),
        *said.values(),
        'Prefill throughput: %.0f, %.0f, %.0f and %.0f tok/s from 126,976 to 1,048,576 tokens. Far-context QA: %.0f%% at 524,288 tokens, %.0f%% at 1,048,576 tokens, %.0f%% with KV fetch disabled' % (
            *speed, *(100 * a / b for a, b in (held, far, nothing))),
        '%s KV cells (%.2f GiB): a pool of %d pages, the last %s tokens' % (format(engine[whole]['args']['ctx_actual'], ','), engine[whole]['kv_bytes'] / GIB, POOL, format(WINDOW * 64, ',')),
        '%d KiB of KV per token, %.1f GiB per session' % (TOKEN_BYTES // 1024, saved[whole]),
        '%.0f min, once per context' % (engine[whole]['read_seconds'] / 60),
        '%.2f s in the engine' % mean[whole],
        'plain RAG with 8 windows of text got %d of %d right, TAT-KV %d' % (count(rag['rag_8']), len(ids), far[0]),
        'With the same text added to the saved session, TAT-KV got %d.' % count(both['kv_and_text_8_chat']),
        'Its peak VRAM was %.2f GiB' % max(x['local_vram_peak_gib'] for x in load('runs/1048576-rag.json')['runs']),
        'Questions with evidence in two places at 524,288 tokens: %d/%d.' % r.count(half, 'examples', 'two_places_524288'),
        '%s answer that was scored as correct was judged wrong' % (overruled or 'No'),
        *speed_said.values(),
        *release_said.values(),
        *other_said.values(),
    ]
    numbers = dict(peak={n: peak(n) for n in LENGTHS}, full=full_kv, speed={n: n / engine[n]['read_seconds'] for n in LENGTHS}, new=held, far=far, nothing=nothing, rag=count(rag['rag_8']), decode=decode_chart, said={**said, **speed_said, **release_said, **other_said})
    return numbers, {'headline': headline, 'results': results, 'cutoffs': cutoffs, 'details': details, 'rescoring': rescoring, 'rag': comparison, 'ragnotes': rag_notes, 'lengths': lengths, 'speed': speed_table + published, **tables, 'sentences': sentences}, problems


def main() -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    _, blocks, problems = measure()
    text = README.read_text('utf-8')
    unsaid = ['README.md should say once: ' + s for s in blocks.pop('sentences', ()) if text.count(s) != 1]
    for name, lines in blocks.items():
        first, last = '<!-- %s:start -->' % name, '<!-- %s:end -->' % name
        if text.count(first) != 1 or text.count(last) != 1:
            problems.append('README.md has no place for the part "%s"' % name)
            continue
        before, rest = text.split(first)
        inside, after = rest.split(last)
        wanted = '\n' + '\n'.join(lines) + '\n'
        if '--write' in sys.argv:
            text = before + first + wanted + last + after
        elif inside != wanted:
            problems.append('README.md differs from the records in the part "%s"' % name)
        print('\n'.join(lines) + '\n')
    if '--write' in sys.argv and not problems:
        README.write_text(text, 'utf-8', newline='\n')
    problems += unsaid
    for p in problems:
        print('PROBLEM: ' + p)
    print('FAILED' if problems else 'OK: every short free answer was scored again, and the recomputed numbers agree with README.md.')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
