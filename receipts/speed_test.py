"""The speed tests on the saved session of 1,048,576 tokens: settings, checks of the records, and their part of README.md.

First test (five runs):   fewer page slots and 2 drafted tokens, with our own build of llama.cpp (without the patch, but with its kernel for batches of 3 to 8 tokens).
Second test (four runs):  208 page slots, 4 drafted tokens and the llama.cpp patch, compared with the settings of v0.1.
Third test (one run):     the same, and the text of 8 windows is read before the question. These are the defaults of v0.2.
"""
from __future__ import annotations

import re
import statistics
from typing import NamedTuple

import mark
from stats import OWN_BUILD, PATCHED_BUILD, TOKEN_BYTES, load, paired_interval, row, two_sided

LONG, SHORT, READING = 'runs/1048576-speed-long.json', 'runs/1048576-speed-short.json', 'runs/1048576-long-text-reading.json'
FAR, NEAR = ('second_half', 'first_half'), ('recent_1048576',)
WINDOW, SLOTS = 64, 512                 # pages at the end of the text that stay in VRAM; page slots of the saved session
LENGTH = 300                            # tokens of a long text at most
HASH = re.compile('[0-9a-f]{64}')


class Setting(NamedTuple):
    test: int
    slots: int                          # page slots in VRAM
    draft: int = 0                      # tokens drafted per batch
    relaxed: float = 0.0                # a drafted token is also kept if its probability is at least this share of the best one
    text: int = 0                       # windows whose text is read before the question


SETTINGS = {
    '512': Setting(1, 512), '512-draft-2': Setting(1, 512, 2), '256': Setting(1, 256), '256-draft-2': Setting(1, 256, 2), '512-again': Setting(1, 512),
    '512-later': Setting(2, 512), '208-draft-4-relaxed': Setting(2, 208, 4, 0.2), '208-draft-4': Setting(2, 208, 4), '208-draft-4-relaxed-again': Setting(2, 208, 4, 0.2),
    '208-draft-4-relaxed-text-8': Setting(3, 208, 4, 0.2, 8),
}
FIRST, SECOND, THIRD = ([n for n, s in SETTINGS.items() if s.test == t] for t in (1, 2, 3))
RELAXED = ('208-draft-4-relaxed', '208-draft-4-relaxed-again')
DEFAULT = '208-draft-4-relaxed-text-8'
PAIRS = {                               # settings whose long texts were read side by side, and the topics
    ('512-later', RELAXED[0]): lambda r: r.topics[2],
    (RELAXED[0], DEFAULT): lambda r: sorted(set(r.topics[2]) & set(r.topics[3])),
}
CUTOFFS = {                             # fixed before each test. far, near, ttft, stuck: at most this much worse than the run it is compared with (the third test: the settings of v0.1 plus the same text)
    1: dict(far=4, near=2, times=1.10, ttft=0.10, vram=9.5),
    2: dict(far=4, near=2, speed=100.0, ttft=0.10, vram=9.5, stuck=2),
    3: dict(far=4, near=2, speed=100.0, ttft=0.10, vram=9.5, stuck=2),
}


def check(r) -> None:
    """Loads the records into r.speed, r.short and r.long, and adds everything that does not fit to r.problems."""
    r.speed = {name: load('runs/1048576-speed-%s.json' % name) for name in SETTINGS}
    check_settings(r)
    check_short(r)
    check_long(r)
    check_reading(r)


def check_settings(r) -> None:
    """Page slots, drafting and build of llama.cpp as named, and the same saved session in every run."""
    saved, vocabularies = r.read[1048576]['engine_report'], set()
    for name, s in SETTINGS.items():
        file, e = 'runs/1048576-speed-%s.json' % name, r.speed[name]['engine_report']
        a, shrunk = e['args'], (e['session'].get('shrink_pool') or {}).get('to', SLOTS)
        if (a['prefix'], a['window_pages'], a['pool_pages'], shrunk, a.get('mtp_draft') or 0, a.get('mtp_accept_ratio') or 0) != (1048576, WINDOW, s.slots, s.slots, s.draft, s.relaxed) \
                or a['ctx_actual'] != (s.slots + WINDOW) * 64 + 4096 or e['kv_bytes'] != a['ctx_actual'] * TOKEN_BYTES:
            r.problems.append('%s: other settings than described' % file)
        if e['dll_manifest_sha256'] != (PATCHED_BUILD if s.test > 1 and s.draft else OWN_BUILD):
            r.problems.append('%s: another build of llama.cpp than described' % file)
        if s.test > 1 and s.draft:      # drafts from the head and from the text, limited to a list of tokens
            vocabularies.add(a.get('mtp_vocab_sha256'))
            if a.get('mtp_chain') is not True or a.get('mtp_lookup_min') != 3 or not r.speed[name].get('environment'):
                r.problems.append('%s: other settings for the drafts than described' % file)
        if any(e[k] != saved[k] or not HASH.fullmatch(str(e[k])) for k in ('shelf_sha256', 'recurrent_sha256')):
            r.problems.append('%s: the reopened state is not the saved one' % file)
    if len(vocabularies) != 1:
        r.problems.append('the runs with the patch did not draft from the same list of tokens')


def timed(x: dict, s: Setting) -> bool:
    """The times are in order, and the counts of a drafted answer add up: one token from the prompt, one per batch, and the accepted drafts."""
    n, m = x['n_generated'], x.get('mtp')
    start, end = x.get('first_word_seconds'), (x.get('seconds') or {}).get('total')
    if any(type(t) not in (int, float) for t in (start, end)) or not 0 < start <= end or (n > 1 and start == end):
        return False
    if not s.draft:
        return m is None
    if not isinstance(m, dict) or any(type(m.get(k)) is not int or m[k] < 0 for k in ('rounds', 'drafted', 'accepted')):
        return False
    others = m.get('loose', 0)          # accepted although another token was more likely
    return m['accepted'] <= m['drafted'] <= s.draft * m['rounds'] and n == 1 + m['rounds'] + m['accepted'] and type(others) is int and 0 <= others <= (m['accepted'] if s.relaxed else 0)


def check_short(r) -> None:
    r.check_source(SHORT, list(r.speed.values()))
    r.short = r.unique(SHORT, 'answers', lambda x: (x['question'], x['setting']))
    r.same(SHORT, r.short, {(i, name) for i in r.ids(*FAR, *NEAR) for name in SETTINGS})
    for (i, name), x in r.short.items():
        text, n, stop, s = x.get('text'), x.get('n_generated'), x.get('stop_reason'), SETTINGS.get(name)
        good = i in r.questions and s and isinstance(text, str) and type(n) is int and 1 <= n <= 32 \
            and stop in ('eog', 'max_new') and (stop != 'max_new' or n == 32) and type(x.get('answer_pages_fetched')) is bool \
            and (type(x.get('evidence_in_prompt')) is bool) == bool(s.text) \
            and x.get('right') is bool(mark.right(mark.first_line(text), r.questions[i]['expected'])) \
            and (n == 1 or 0.5 <= len(text) / n <= 4) and timed(x, s)
        if not good:
            r.problems.append('%s: no usable answer, or scored differently: %s %s' % (SHORT, i, name))
        elif (s.slots, s.draft) == (SLOTS, 0) and text != r.answers[1048576].get((i, 'chat'), {}).get('text'):
            r.problems.append('%s: another text than in 1048576-answers.json with the same settings: %s %s' % (SHORT, i, name))
        elif name in RELAXED and text != r.short.get((i, RELAXED[0]), {}).get('text'):
            r.problems.append('%s: the two runs with the same settings wrote different answers: %s' % (SHORT, i))


def check_long(r) -> None:
    r.check_source(LONG, list(r.speed.values()))
    r.long = r.unique(LONG, 'answers', lambda x: (x['question'], x['setting'], x.get('time', 1)))
    r.tuned = load(LONG)['topics_used_for_tuning']
    r.topics = {t: sorted({i for i, name, _ in r.long if name in names}) for t, names in ((1, FIRST), (2, SECOND), (3, THIRD))}
    r.fresh = [i for i in r.topics[2] if i not in r.tuned]
    r.same(LONG, r.long, {(i, name, time) for name, s in SETTINGS.items() for i in r.topics[s.test] for time in ((1, 2) if s.test == 3 else (1,))})
    if [len(r.topics[t]) for t in (1, 2, 3)] != [12, 24, 24] or r.topics[1] != r.tuned or len(r.fresh) != 12 or set(r.topics[3]) & set(r.tuned) \
            or not {i for topics in r.topics.values() for i in topics} <= set(r.ids(*FAR)):
        r.problems.append('%s: other topics than described' % LONG)
    for (i, name, _), x in r.long.items():
        n, stop = x.get('n_generated'), x.get('stop_reason')
        if name not in SETTINGS or type(n) is not int or not LENGTH / 2 <= n <= LENGTH or stop not in ('eog', 'max_new') or (stop == 'max_new' and n != LENGTH) or type(x.get('repeating')) is not bool \
                or not HASH.fullmatch(str(x.get('text_sha256'))) or not timed(x, SETTINGS[name]):
            r.problems.append('%s: no usable record: %s %s' % (LONG, i, name))
    text = lambda i, name, time=1: r.long.get((i, name, time), {}).get('text_sha256')
    if any(len({text(i, name) for name in names}) > 1 for names, topics in ((('512', '512-again', '512-later'), r.tuned), (RELAXED, r.topics[2])) for i in topics) \
            or any(text(i, DEFAULT, 1) != text(i, DEFAULT, 2) for i in r.topics[3]):
        r.problems.append('%s: runs with the same settings wrote different texts' % LONG)
    if len({(x.get('text_sha256'), x.get('repeating')) for x in r.long.values()}) != len({x.get('text_sha256') for x in r.long.values()}):
        r.problems.append('%s: the same text is recorded with and without a repetition' % LONG)


def check_reading(r) -> None:
    """Two judges read the texts of two settings side by side, without knowing which is which."""
    r.reading = r.unique(READING, 'answers', lambda x: (x['question'], tuple(sorted(x['broken']))))
    r.same(READING, r.reading, {(i, tuple(sorted(pair))) for pair, topics in PAIRS.items() for i in topics(r)})
    for (i, pair), x in r.reading.items():
        if any(len(b) != 2 or any(type(y) is not bool for y in b) for b in x['broken'].values()) or len(x['better']) != 2 or not set(x['better']) <= {*pair, 'same'}:
            r.problems.append('%s: a reading is missing: %s' % (READING, i))


def rate(rows: list) -> float:
    """Tokens after the first one, per second after the first token."""
    return sum(x['n_generated'] - 1 for x in rows) / sum(x['seconds']['total'] - x['first_word_seconds'] for x in rows)


SAID = {                     # what README.md says about the speed tests, with the names of the numbers
    'others': 'In the long texts of the third test, %(others_long).1f%% of the tokens were not the first choice of the model',
    'kv': 'the relaxed setting without text got %(kv_new)d far questions right that v0.1 got wrong, and %(kv_old)d the other way round (difference %(kv_diff)+.1f points, 95%% CI %(kv_low)+.1f to %(kv_high)+.1f)',
    'text': 'With the text of 8 windows, %(text_new)d far questions were right only with the defaults of v0.2, and %(text_old)d only with the same prompt and the settings of v0.1 (%(far)d and %(far_before)d of 198 right, 95%% CI of the difference %(text_low)+.1f to %(text_high)+.1f points)',
    'near': '%(near_v01)d of the 24 near questions were right with the settings of v0.1, %(near_kv)d with relaxed drafting, and %(near)d with the text of 8 windows, no matter whether the other settings were those of v0.1 or of v0.2',
    'cutoffs': 'at most %(cut_far)d far and %(cut_near)d near questions fewer, a median TTFT at most %(cut_ttft).2f s longer, and at most %(cut_vram).1f GiB of VRAM; in the first test at least %(cut_times).2f times the throughput of v0.1, in the second and third at least %(cut_speed).0f tok/s and at most %(cut_stuck)d more texts stuck in a repetition loop',
    'baseline': 'The third was compared with the settings of v0.1 plus the same text of 8 windows (second row: %(far_before)d far and %(near_before)d near questions right, TTFT %(ttft_before).2f s)',
    'missed': 'Against v0.1 itself, they would have missed two: %(near_less)d near questions fewer, and a TTFT %(ttft_more).1f s longer',
    'against': 'The defaults of v0.2 got more far questions right than v0.1 as it was released (%(far)d instead of %(far_v01)d) but fewer near ones (%(near)d instead of %(near_v01)d). The first token comes later (median %(ttft).2f s instead of %(ttft_v01).2f s), and a short answer takes longer as a whole (mean %(total_text).2f s instead of %(total_kv_v01).2f s)',
    'memory': 'Drafting 2 tokens takes about %(draft_vram).1f GiB of VRAM: %(vram_512).2f GiB without and %(vram_512_draft).2f with drafting at 512 page slots, %(vram_256).2f and %(vram_256_draft).2f at 256. With 208 page slots, 4 tokens drafted and the patch, the peak was %(vram).2f GiB; its parts were not measured separately',
    'reading': 'both marked %(broken_v01)d of the 24 texts with the settings of v0.1, and %(broken_relaxed)d with relaxed drafting',
    'readingtext': 'both marked %(broken_kv)d of the texts written without the text of the windows, and %(broken_text)d of those written with it (otherwise the defaults of v0.2)',
    'usable': '%(usable)d of the 12 topics were free of repetition loops in every run, and only these count.',
    'again': 'A second run with the settings of v0.1 at the end gave %(again).1f tok/s and the same texts.',
    'others512': 'With 512 page slots and 2 drafted tokens it was %(draft_512).1f tok/s, with 256 page slots and no drafting %(slots_256).1f.',
    'relaxed': 'two runs with the same relaxed settings gave %(relaxed_1).1f and %(relaxed_2).1f tok/s and the same texts',
    'all': 'With the 12 topics of the first test included, the speeds are %(all_v01).1f (v0.1), %(all_strict).1f (strict) and %(all_relaxed).1f tok/s (relaxed).',
    'passes': 'the first pass over the 24 topics gave %(pass_1).1f, the second %(pass_2).1f tok/s, with the same texts',
    'accepted': '%(accepted).0f%% of the drafted tokens were kept, and one batch of the main model gave %(per_batch).1f tokens on average',
    'total': 'from %(total_kv_v01).2f to %(total_kv).2f s per answer',
}


def measure(r) -> tuple:
    """(numbers, table for README.md, sentences of README.md by name)."""
    problems = r.problems
    far, near = ({name: [r.short[i, name] for i in r.ids(*sets)] for name in SETTINGS} for sets in (FAR, NEAR))
    right = {name: tuple(sum(x['right'] for x in rows[name]) for rows in (far, near)) for name in SETTINGS}
    ttft = {name: statistics.median(x['first_word_seconds'] for x in far[name] + near[name]) for name in SETTINGS}
    vram = {name: r.speed[name]['measured_by_launcher']['local_vram_peak_gib'] for name in SETTINGS}
    texts = lambda name, topics, times=(1,): [r.long[i, name, t] for i in topics for t in times]
    stuck = lambda name, times=(1,): [i for i in r.topics[SETTINGS[name].test] if any(r.long[i, name, t]['repeating'] for t in times)]
    free = lambda name, topics: texts(name, [i for i in topics if i not in stuck(name)])           # a repetition is easy to draft, so it does not count in the speed

    usable = [i for i in r.topics[1] if not any(i in stuck(name) for name in FIRST)]
    speed = {name: rate(texts(name, usable)) for name in FIRST}
    base = (speed['512'] + speed['512-again']) / 2
    c = CUTOFFS[1]
    changed = ['512-draft-2', '256', '256-draft-2']
    if len(usable) < 6 or max(changed, key=speed.get) != '256-draft-2' or not all(
            right[n][0] >= right['512'][0] - c['far'] and right[n][1] >= right['512'][1] - c['near'] and speed[n] >= c['times'] * base and speed[n] > max(speed['512'], speed['512-again'])
            and ttft[n] <= (ttft['512'] + ttft['512-again']) / 2 + c['ttft'] and vram[n] <= c['vram'] for n in changed):
        problems.append('the first speed test does not read as described')

    fresh = [i for i in r.fresh if not any(i in stuck(name) for name in RELAXED)]
    relaxed = rate([x for name in RELAXED for x in texts(name, fresh)])
    strict, later = (rate(free(name, r.fresh)) for name in ('208-draft-4', '512-later'))
    c = CUTOFFS[2]
    if len(fresh) != 12 or relaxed < c['speed'] or right[RELAXED[0]][0] < right['512-later'][0] - c['far'] or right[RELAXED[0]][1] < right['512-later'][1] - c['near'] \
            or any(ttft[n] > ttft['512-later'] + c['ttft'] or vram[n] > c['vram'] for n in RELAXED) or len(stuck(RELAXED[0])) > len(stuck('512-later')) + c['stuck']:
        problems.append('the second speed test does not read as described')

    default = rate(texts(DEFAULT, r.topics[3], (1, 2)))
    before = {name: [r.reread[i, 'kv_and_text_8_chat'] for i in r.ids(*sets)] for name, sets in (('far', FAR), ('near', NEAR))}
    earlier = tuple(sum(x['right'] for x in before[k]) for k in ('far', 'near'))
    c = CUTOFFS[3]
    waited = statistics.median(x['first_word_seconds'] for x in before['far'] + before['near'])
    if stuck(DEFAULT, (1, 2)) or default < c['speed'] or right[DEFAULT][0] < earlier[0] - c['far'] or right[DEFAULT][1] < earlier[1] - c['near'] or vram[DEFAULT] > c['vram'] or ttft[DEFAULT] > waited + c['ttft']:
        problems.append('the third speed test does not read as described')
    v01 = right['512-later']
    if earlier[1] != right[DEFAULT][1] or not (right[DEFAULT][0] > v01[0] and right[DEFAULT][1] < v01[1] - c['near'] and ttft[DEFAULT] > ttft['512-later'] + c['ttft']):
        problems.append('the comparison of v0.2 with v0.1 does not read as described')

    kv_new, kv_old, _ = two_sided(far[RELAXED[0]], far['512-later'])
    text_new, text_old, _ = two_sided(far[DEFAULT], before['far'])
    n = len(far[DEFAULT])
    written = texts(DEFAULT, r.topics[3], (1, 2))
    drafts = [x['mtp'] for x in written]
    total = lambda name: statistics.mean(x['seconds']['total'] for x in far[name] + near[name])
    numbers = dict(
        usable=len(usable), again=speed['512-again'], draft_512=speed['512-draft-2'], slots_256=speed['256'], first_v01=speed['512'], later=later, strict=strict, relaxed=relaxed, default=default,
        all_v01=rate(free('512-later', r.topics[2])), all_strict=rate(free('208-draft-4', r.topics[2])), all_relaxed=rate([x for name in RELAXED for x in free(name, r.topics[2])]),
        relaxed_1=rate(texts(RELAXED[0], fresh)), relaxed_2=rate(texts(RELAXED[1], fresh)), pass_1=rate(texts(DEFAULT, r.topics[3])), pass_2=rate(texts(DEFAULT, r.topics[3], (2,))),
        others_long=100 * sum(m['loose'] for m in drafts) / sum(x['n_generated'] for x in written), accepted=100 * sum(m['accepted'] for m in drafts) / sum(m['drafted'] for m in drafts), per_batch=1 + sum(m['accepted'] for m in drafts) / sum(m['rounds'] for m in drafts),
        kv_new=kv_new, kv_old=kv_old, kv_diff=100 * (kv_new - kv_old) / n, text_new=text_new, text_old=text_old,
        **dict(zip(('kv_low', 'kv_high'), (100 * x for x in paired_interval(kv_new, kv_old, n)))), **dict(zip(('text_low', 'text_high'), (100 * x for x in paired_interval(text_new, text_old, n)))),
        total_kv_v01=total('512-later'), total_kv=total(RELAXED[0]), total_text=total(DEFAULT), far=right[DEFAULT][0], ttft=ttft[DEFAULT], vram=vram[DEFAULT], far_kv=right[RELAXED[0]][0], ttft_kv=ttft[RELAXED[0]], far_before=earlier[0], near_before=earlier[1], ttft_before=waited, far_v01=v01[0], ttft_v01=ttft['512-later'],
        vram_512=vram['512'], vram_512_draft=vram['512-draft-2'], vram_256=vram['256'], vram_256_draft=vram['256-draft-2'], draft_vram=(vram['512-draft-2'] - vram['512'] + vram['256-draft-2'] - vram['256']) / 2,
        **{key: sum(all(x['broken'][name]) for (_, names), x in r.reading.items() if names == tuple(sorted(pair))) for pair, keys in zip(PAIRS, (('broken_v01', 'broken_relaxed'), ('broken_kv', 'broken_text'))) for name, key in zip(pair, keys)},
        near_v01=v01[1], near_kv=right[RELAXED[0]][1], near=right[DEFAULT][1], near_less=v01[1] - right[DEFAULT][1], ttft_more=ttft[DEFAULT] - ttft['512-later'],
        chart={'v01': (speed['512'], v01[0]), 'default': (default, right[DEFAULT][0]), 'strict': (strict, right['208-draft-4'][0]), 'relaxed': (relaxed, right[RELAXED[0]][0])},
        cut_far=CUTOFFS[1]['far'], cut_near=CUTOFFS[1]['near'], cut_ttft=CUTOFFS[1]['ttft'], cut_vram=CUTOFFS[1]['vram'], cut_times=CUTOFFS[1]['times'], cut_speed=CUTOFFS[2]['speed'], cut_stuck=CUTOFFS[2]['stuck'])

    def line(name: str, library: str, decode: str, key: str, times: tuple = (1,)) -> str:
        return row(name, [library, decode, '%d/%d' % (right[key][0], n), '%d/%d' % (right[key][1], len(near[key])), '%.2f s' % ttft[key], '%.2f GiB' % vram[key], '%d of %d' % (len(stuck(key, times)), len(r.topics[SETTINGS[key].test]))])

    table = [
        '| Settings while answering, 1,048,576 tokens | llama.cpp | Decode (long texts) | Far questions | Near questions | TTFT in the engine, median | Peak VRAM (process) | Topics with a text stuck in a repetition loop |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
        line('512 page slots, no drafting (v0.1)', 'own build', '%.1f and %.1f tok/s' % (speed['512'], later), '512-later'),
        row('The same, plus the text of 8 windows', ['own build', 'not measured', '%d/%d' % (earlier[0], n), '%d/%d' % (earlier[1], len(before['near'])), '%.2f s' % waited, '–', '–']),
        line('256 page slots, 2 tokens drafted, strict', 'own build', '%.1f tok/s' % speed['256-draft-2'], '256-draft-2'),
        line('208 page slots, 4 tokens drafted, strict', 'patched', '%.1f tok/s' % strict, '208-draft-4'),
        line('208 page slots, 4 tokens drafted, relaxed', 'patched', '%.1f tok/s' % relaxed, RELAXED[0]),
        line('**The same, plus the text of 8 windows (defaults of v0.2)**', 'patched', '**%.1f tok/s**' % default, DEFAULT, (1, 2)),
    ]
    return numbers, table, {name: s % numbers for name, s in SAID.items()}
