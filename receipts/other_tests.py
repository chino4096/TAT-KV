"""The smaller tests on the saved session of 1,048,576 tokens: questions about several places, explanations with several facts, and code."""
from __future__ import annotations

import re
import statistics

import mark_list
from stats import interval, load, paired_interval, row, sign_flips, two_sided

PLACES, EXPLANATIONS, CODE = ('runs/1048576-%s.json' % name for name in ('several-places', 'explanations', 'code'))
PARTS = {'choosing': 40, 'main': 120}
KINDS = ('chain', 'overlap', 'list', 'change', 'difference')
OURS = {'kv_64_and_text_8': 'TAT-KV, KV of 64 windows and text of 8', 'kv_64': 'TAT-KV, KV of 64 windows'}
RIVALS = {'rag_64': 'Plain RAG, text of 64 windows', 'rag_two_searches': 'Plain RAG, two searches, text of 8 windows each', 'rag_8': 'Plain RAG, text of 8 windows'}
REFERENCES = {'rag_8_bm25_only': 'Reference: plain RAG, text of 8 windows, BM25 only', 'evidence_text': 'Reference: `llama-server`, text of the evidence pages and their neighbors',
              'evidence_text_after_context': 'Reference: TAT-KV, the same text, no KV fetched', 'evidence_kv': 'Reference: TAT-KV, KV of the same pages', 'no_text': 'Reference: `llama-server`, the question alone'}
FORMS = {**OURS, **RIVALS, **REFERENCES}
WRITTEN = {'kv_64_and_text_8': 'TAT-KV, KV of 64 windows and text of 8, all at once', 'kv_64_and_text_8_in_sections': 'TAT-KV, KV of 64 windows and text of 8, in sections', 'rag_64': 'Plain RAG, text of 64 windows, all at once',
           'rag_64_in_sections': 'Plain RAG, text of 64 windows, in sections', 'kv_8': 'TAT-KV, KV of 8 windows, all at once', 'kv_64_and_text_8_twice': 'TAT-KV, KV of 64 windows and text of 8, all at once, message twice'}
TOPICS, FACTS, TASKS = 45, 210, 164
CODERS = {'208-draft-4-relaxed': 'TAT-KV, 1,048,576 tokens open, relaxed', '208-draft-4': 'TAT-KV, 1,048,576 tokens open, strict', 'llama-server': '`llama-server`, empty context, strict'}
HASH = re.compile('[0-9a-f]{64}')


def check(r) -> None:
    """Loads the records into r.several, r.explanations and r.code, and adds everything that does not fit to r.problems."""
    check_several(r)
    check_explanations(r)
    check_code(r)


def positive(*values) -> bool:
    return all(type(v) in (int, float) and v > 0 for v in values)


def check_several(r) -> None:
    r.places = r.unique(PLACES, 'questions', lambda q: q['id'])
    for i, q in r.places.items():
        if q['part'] not in PARTS or q['kind'] not in KINDS or not q['question'].strip() or not q['expected'] or any(not isinstance(x, str) or not x.strip() for x in q['expected']) \
                or any(type(q[k]) is not bool for k in ('in_order', 'answerable_with_a_place_missing')) \
                or len(q['pages']) < 2 or q['pages'] != sorted(set(q['pages'])) or any(type(p) is not int or not 0 <= p < 16384 for p in q['pages']):
            r.problems.append('%s: a text is missing, or the pages do not fit: %s' % (PLACES, i))
    if {part: sum(q['part'] == part for q in r.places.values()) for part in PARTS} != PARTS:
        r.problems.append('%s: another number of questions' % PLACES)
    r.several = r.unique(PLACES, 'answers', lambda x: (x['question'], x['form']))
    r.same(PLACES, r.several, {(i, form) for i in r.places for form in FORMS})
    for (i, form), x in r.several.items():
        q, text = r.places.get(i), x.get('text')
        if not q or not isinstance(text, str) or type(x.get('evidence_there')) is not bool or type(x.get('n_prompt')) is not int or not positive(x['n_prompt'], x.get('first_token_seconds')) \
                or x.get('right') is not mark_list.right(text, q['expected'], q['in_order']):
            r.problems.append('%s: no usable answer, or scored differently: %s %s' % (PLACES, i, form))


def check_explanations(r) -> None:
    r.explanations = r.unique(EXPLANATIONS, 'answers', lambda x: (x['topic'], x['form']))
    topics = sorted({i for i, _ in r.explanations})
    r.same(EXPLANATIONS, r.explanations, {(i, form) for i in topics for form in WRITTEN})
    for (i, form), x in r.explanations.items():
        facts = x.get('facts_written')
        if not isinstance(facts, list) or not 4 <= len(facts) <= 6 or any(type(f) is not bool for f in facts) or len(facts) != len(r.explanations.get((i, 'rag_64'), x)['facts_written']) \
                or type(x.get('repeating')) is not bool or not HASH.fullmatch(str(x.get('text_sha256'))) or not positive(x.get('n_generated'), x.get('seconds'), x.get('first_token_seconds')) \
                or x['first_token_seconds'] > x['seconds']:
            r.problems.append('%s: no usable record: %s %s' % (EXPLANATIONS, i, form))
    if len(topics) != TOPICS or sum(len(r.explanations.get((i, 'rag_64'), {}).get('facts_written', ())) for i in topics) != FACTS:
        r.problems.append('%s: another number of topics or facts' % EXPLANATIONS)


def check_code(r) -> None:
    r.code = r.unique(CODE, 'answers', lambda x: (x['task'], x['setting']))
    r.same(CODE, r.code, {('HumanEval/%d' % i, name) for i in range(TASKS) for name in CODERS})
    for (i, name), x in r.code.items():
        if any(type(x.get(k)) is not bool for k in ('passed_base', 'passed_plus')) or (x['passed_plus'] and not x['passed_base']) \
                or type(x.get('n_generated')) is not int or not 2 <= x['n_generated'] <= 768 or not positive(x.get('seconds_after_first_token')):
            r.problems.append('%s: no usable record: %s %s' % (CODE, i, name))
    saved = r.read[1048576]['engine_report']['recurrent_sha256']
    if any(s['context'] == 1048576 and (s['recurrent_sha256'] != saved or s['pages_fetched']) for s in load(CODE)['settings'].values()):
        r.problems.append('%s: another saved session, or pages were fetched' % CODE)


SAID = {                     # what README.md says about these tests, with the names of the numbers
    'choosing': 'The best form of each side was chosen on %(choosing)d of these questions, and the two were compared once on the other %(main)d',
    'places': 'TAT-KV got %(ours)d and plain RAG %(rival)d of the %(main)d right: no difference could be shown (%(ours_only)d right only with TAT-KV, %(rival_only)d only with plain RAG, two-sided sign test, p = %(p_places).2f; difference %(places_diff)+.1f points, 95%% CI %(places_low)+.1f to %(places_high)+.1f)',
    'placeslimit': 'On questions about several places, TAT-KV with the fetched KV alone was %(places_less).1f points behind; with 120 questions, no significant difference could be shown',
    'severallimit': 'it answered %(ours)d of %(main)d correctly, and plain RAG %(rival)d',
    'bm25': 'Plain RAG with BM25 alone and 8 windows got %(bm25)d, with the first token after %(bm25_first).2f s; it was planned as a reference, not as a form to choose',
    'sameevidence': 'from the text of the evidence alone, `llama-server` answered %(text_alone)d of %(main)d correctly (first token after %(text_alone_first).2f s); from the same text with the session of 1,048,576 tokens open, TAT-KV answered %(text_after)d (%(text_after_first).2f s)',
    'guess': '%(guess)d of the %(main)d can also be answered when one of the places is missing',
    'topicsfacts': '%(topics)d prompts ask for %(facts)d facts in all, four to six each,',
    'sections': 'written in sections, TAT-KV got %(facts_ours)d and plain RAG %(facts_rival)d of the %(facts)d facts right (exact permutation test over the prompts, p = %(p_sections).3f)',
    'once': 'All at once, it was %(facts_ours_once)d and %(facts_rival_once)d (p = %(p_once).5f)',
    'oncetwice': 'All at once with the message twice (measured later), TAT-KV got %(facts_ours_twice)d facts, and %(loops_twice)s of the %(topics)d texts got stuck (message once: %(facts_ours_once)d and %(loops_once)d). A gain in facts over the message once could not be shown (p = %(p_twice).2f), and plain RAG stays ahead',
    'code': 'solved %(code_relaxed)d of the %(tasks)d tasks with relaxed and %(code_strict)d with strict drafting, `llama-server` %(code_server)d (two-sided sign tests: p = %(p_plus_relaxed).2f and %(p_plus_strict).2f)',
    'codeloss': 'a loss of several points is not excluded either: with the Plus tests, the difference from `llama-server` was %(d_plus_relaxed)+.1f points with relaxed (95%% CI %(low_plus_relaxed)+.1f to %(high_plus_relaxed)+.1f) and %(d_plus_strict)+.1f with strict drafting (%(low_plus_strict)+.1f to %(high_plus_strict)+.1f)',
    'codebase': 'With the original tests it was %(base_relaxed)d, %(base_strict)d and %(base_server)d (p = %(p_base_relaxed).2f and %(p_base_strict).2f)',
}


def measure(r) -> tuple:
    """(tables for README.md, sentences of README.md by name)."""
    part = {name: [i for i, q in r.places.items() if q['part'] == name] for name in PARTS}
    rows = lambda form, name='main': [r.several[i, form] for i in part[name]]
    count = lambda xs: sum(x['right'] for x in xs)
    ours, rival = (max(forms, key=lambda f: count(rows(f, 'choosing'))) for forms in (OURS, RIVALS))
    ours_only, rival_only, p = two_sided(rows(ours), rows(rival))
    low, high = paired_interval(ours_only, rival_only, PARTS['main'])
    if (ours, rival) != ('kv_64_and_text_8', 'rag_64') or p < 0.05 or count(rows(ours)) >= count(rows(rival)):
        r.problems.append('the questions about several places do not read as described')

    def line(form: str) -> str:
        xs, name = rows(form), FORMS[form]
        return row('**%s** (chosen)' % name if form in (ours, rival) else name, [
            format(round(statistics.mean(x['n_prompt'] for x in xs)), ','), '%.2f s' % statistics.mean(x['first_token_seconds'] for x in xs), '%d/%d' % (sum(x['evidence_there'] for x in xs), len(xs)),
            '%d/%d (%.0f%%)' % (count(xs), len(xs), 100 * count(xs) / len(xs)), interval(count(xs), len(xs))])

    several = ['| 1,048,576 tokens, %d questions with evidence in 2 to 5 places | Prompt tokens per query | Time to first token, mean (with the search) | All evidence found | Correct | 95%% CI |' % PARTS['main'], '|---|---:|---:|---:|---:|---:|', *map(line, FORMS)]

    topics = sorted({i for i, _ in r.explanations})
    texts = lambda form: [r.explanations[i, form] for i in topics]
    facts = lambda form: sum(sum(x['facts_written']) for x in texts(form))
    middle = lambda form, key: statistics.median(x[key] for x in texts(form))
    parts = lambda x: 60 * sum(x['facts_written']) // len(x['facts_written'])           # 4, 5 and 6 facts divide 60
    flips = lambda a, b: sign_flips([parts(x) - parts(y) for x, y in zip(texts(a), texts(b))])
    p_sections, p_once = flips('kv_64_and_text_8_in_sections', 'rag_64_in_sections'), flips('kv_64_and_text_8', 'rag_64')
    p_twice = sign_flips([sum(x['facts_written']) - sum(y['facts_written']) for x, y in zip(texts('kv_64_and_text_8_twice'), texts('kv_64_and_text_8'))])          # as planned for this comparison: facts, not shares
    loops = lambda form: sum(x['repeating'] for x in texts(form))
    if not (p_sections < 0.05 and p_once < 0.05 and p_twice >= 0.05 and facts('kv_64_and_text_8') < facts('kv_64_and_text_8_twice') < facts('rag_64') and loops('kv_64_and_text_8_twice') < loops('kv_64_and_text_8') and facts('rag_64_in_sections') > facts('kv_64_and_text_8_in_sections') and facts('rag_64') > facts('kv_64_and_text_8')):
        r.problems.append('the explanations do not read as described')
    written = ['| %d prompts that ask for %d facts | Facts right | Time to first token, median (with the search) | Time for the whole text, median | Texts stuck in a repetition loop |' % (TOPICS, FACTS), '|---|---:|---:|---:|---:|',
               *(row(name, ['%d/%d (%.0f%%)' % (facts(form), FACTS, 100 * facts(form) / FACTS), '%.1f s' % middle(form, 'first_token_seconds'), '%.1f s' % middle(form, 'seconds'), '%d of %d' % (sum(x['repeating'] for x in texts(form)), TOPICS)]) for form, name in WRITTEN.items())]

    tasks = lambda name: [r.code[k] for k in r.code if k[1] == name]
    passed = lambda name, key: sum(x[key] for x in tasks(name))
    code = ['| HumanEval+, %d tasks | Original tests | Plus tests | Decode (not comparable) |' % TASKS, '|---|---:|---:|---:|',
            *(row(text, ['%d (%.0f%%)' % (passed(name, key), 100 * passed(name, key) / TASKS) for key in ('passed_base', 'passed_plus')] + ['%.0f tok/s' % (sum(x['n_generated'] - 1 for x in tasks(name)) / sum(x['seconds_after_first_token'] for x in tasks(name)))]) for name, text in CODERS.items())]
    chance, apart = {}, {}
    for way, name in {'relaxed': '208-draft-4-relaxed', 'strict': '208-draft-4'}.items():
        for tests in ('base', 'plus'):
            more, less, p_code = two_sided(*([dict(right=r.code['HumanEval/%d' % i, n]['passed_' + tests]) for i in range(TASKS)] for n in (name, 'llama-server')))
            chance['p_%s_%s' % (tests, way)], (lowest, highest) = p_code, paired_interval(more, less, TASKS)
            apart |= {'d_%s_%s' % (tests, way): 100 * (more - less) / TASKS, 'low_%s_%s' % (tests, way): 100 * lowest, 'high_%s_%s' % (tests, way): 100 * highest}
    if min(chance.values()) < 0.05:
        r.problems.append('the code test does not read as described')

    numbers = dict(choosing=PARTS['choosing'], main=PARTS['main'], ours=count(rows(ours)), rival=count(rows(rival)), ours_only=ours_only, rival_only=rival_only, p_places=p, places_diff=100 * (ours_only - rival_only) / PARTS['main'], places_low=100 * low, places_high=100 * high,
                   places_less=100 * (rival_only - ours_only) / PARTS['main'], bm25=count(rows('rag_8_bm25_only')), bm25_first=statistics.mean(x['first_token_seconds'] for x in rows('rag_8_bm25_only')),
                   guess=sum(r.places[i]['answerable_with_a_place_missing'] for i in part['main']), topics=TOPICS, facts=FACTS, facts_ours=facts('kv_64_and_text_8_in_sections'), facts_rival=facts('rag_64_in_sections'), p_sections=p_sections,
                   facts_ours_once=facts('kv_64_and_text_8'), facts_rival_once=facts('rag_64'), p_once=p_once, facts_ours_twice=facts('kv_64_and_text_8_twice'), p_twice=p_twice, loops_once=loops('kv_64_and_text_8'), loops_twice=loops('kv_64_and_text_8_twice') or 'none', tasks=TASKS, code_relaxed=passed('208-draft-4-relaxed', 'passed_plus'), code_strict=passed('208-draft-4', 'passed_plus'), code_server=passed('llama-server', 'passed_plus'),
                   base_relaxed=passed('208-draft-4-relaxed', 'passed_base'), base_strict=passed('208-draft-4', 'passed_base'), base_server=passed('llama-server', 'passed_base'), **chance, **apart,
                   **{key: value for name, form in (('text_alone', 'evidence_text'), ('text_after', 'evidence_text_after_context')) for key, value in ((name, count(rows(form))), (name + '_first', statistics.mean(x['first_token_seconds'] for x in rows(form))))})
    return {'several': several, 'explanations': written, 'code': code}, {name: s % numbers for name, s in SAID.items()}
