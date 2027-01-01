"""Questions about a text as a whole: which key points each answer covers, marked by two LLM judges.

The answers are not included, because they quote the texts; their SHA-256 is.
"""
from __future__ import annotations

import math
import statistics

from speed_test import HASH
from stats import holm, row, sign_flips

NAME = 'runs/whole-text.json'
TEXTS = {'transcripts': (1048576, 20), 'annual_reports': (452608, 10)}        # tokens, questions in each group
KINDS = {'change', 'list', 'overall', 'absent'}
JUDGES = ('first', 'second')
LABELS = {'kv_64_and_text_8': 'TAT-KV: KV of 64 windows and text of 8',
          'text_8_session_open': 'TAT-KV without the fetched KV: text of 8',
          'text_8': '`llama-server`, empty context: text of 8',
          'text_64': 'Plain RAG: text of 64 windows',
          'text_64_fewer_headings': 'Plain RAG with the headings of the 8 best windows only'}
GROUPS = ('first', 'second')
# round of marking: group of questions, forms. The forms of LABELS are in the table of rounds 1 and 2, the other ones only in STEPS
ROUNDS = {1: ('first', ('kv_64_and_text_8', 'text_8_session_open', 'text_8', 'text_64', 'headed_64_and_text_8', 'raw_64_and_text_8', 'kv_64_short_context_and_text_8')),
          2: ('second', ('kv_64_and_text_8', 'text_64', 'text_64_fewer_headings')),
          3: ('second', ('text_64_fewer_headings', 'headed_64_and_text_8', 'separated_64_and_text_8', 'raw_64_and_text_8', 'kv_64_short_context_and_text_8', 'kv_64_and_text_8', 'text_8'))}
# line of the table, and for each of the two sets: round, form, form that is subtracted from it
STEPS = (('Plain RAG instead of TAT-KV', (1, 'text_64', 'kv_64_and_text_8'), (2, 'text_64', 'kv_64_and_text_8')),
         ('Step 1: all 64 windows in one message, not before it with 8 of them again in it', (1, 'text_64', 'headed_64_and_text_8'), (3, 'text_64_fewer_headings', 'separated_64_and_text_8')),
         ('Step 2: the windows before the message with headings and separators, not only raw tokens', (1, 'headed_64_and_text_8', 'raw_64_and_text_8'), (3, 'headed_64_and_text_8', 'raw_64_and_text_8')),
         ('Step 3: raw tokens in `llama-server`, not saved and restored KV', (1, 'raw_64_and_text_8', 'kv_64_short_context_and_text_8'), (3, 'raw_64_and_text_8', 'kv_64_short_context_and_text_8')),
         ('Step 4: this KV from a short session, not from the long one', (1, 'kv_64_short_context_and_text_8', 'kv_64_and_text_8'), (3, 'kv_64_short_context_and_text_8', 'kv_64_and_text_8')),
         ('TAT-KV instead of the text of the 8 windows alone in an empty context', (1, 'kv_64_and_text_8', 'text_8'), (3, 'kv_64_and_text_8', 'text_8')))
MAIN = (('place3', STEPS[1][2]), ('separators', (3, 'separated_64_and_text_8', 'raw_64_and_text_8')), ('restore3', STEPS[3][2]), ('long3', STEPS[4][2]))      # the comparisons of round 3 that are corrected together
QUESTIONS = 30        # in each group
T95 = 2.04523         # 97.5 % point of the t distribution, 29 degrees of freedom


def check(r) -> None:
    """Loads the records into r.broad and r.marks, and adds everything that does not fit to r.problems."""
    r.broad = r.unique(NAME, 'questions', lambda q: q['id'])
    r.marks = r.unique(NAME, 'marks', lambda x: (x['round'], x['question'], x['form'], x['judge']))
    for group in GROUPS:
        found = [q['text'] for q in r.broad.values() if q['group'] == group]
        if len(found) != sum(n for _, n in TEXTS.values()) or any(found.count(t) != n for t, (_, n) in TEXTS.items()):
            r.problems.append('%s: the group "%s" does not have the number of questions described' % (NAME, group))
    for i, q in r.broad.items():
        words = [q['question'], *q['key_points']] if isinstance(q['key_points'], list) else [None]
        if q['group'] not in GROUPS or q['kind'] not in KINDS or any(not isinstance(w, str) or not w.strip() for w in words) or len(words) < 3 or len(set(words)) != len(words):
            r.problems.append('%s: not a usable question: %s' % (NAME, i))
    if len({q['question'].strip() for q in r.broad.values()}) != len(r.broad):
        r.problems.append('%s: the same question twice' % NAME)
    r.same(NAME, r.marks, {(turn, i, form, judge) for turn, (group, forms) in ROUNDS.items() for i in ids(r, group) for form in forms for judge in JUDGES})
    answers = {}
    for (turn, i, form, judge), x in r.marks.items():
        points = r.broad.get(i, {}).get('key_points', ())
        if not isinstance(x['covered'], list) or len(x['covered']) != len(points) or any(type(c) is not bool for c in x['covered']) or type(x['wrong_statements']) is not int or x['wrong_statements'] < 0 or not HASH.fullmatch(x['answer_sha256']):
            r.problems.append('%s: not a usable mark: %s %s %s %s' % (NAME, turn, i, form, judge))
        if answers.setdefault((i, form), x['answer_sha256']) != x['answer_sha256']:
            r.problems.append('%s: not the same answer for both judges and in all rounds: %s %s' % (NAME, i, form))
    for turn, (group, forms) in ROUNDS.items():
        seen = [[answers.get((i, form)) for i in ids(r, group)] for form in forms]
        if any(len(set(a)) != len(a) for a in seen) or len({tuple(a) for a in seen}) != len(seen):
            r.problems.append('%s: the same answer to two questions, or from two forms to all of them: round %s' % (NAME, turn))


def ids(r, group: str, text: str = '') -> list:
    return [i for i, q in r.broad.items() if q['group'] == group and text in ('', q['text'])]


def covered(r, turn: int, form: str, judge: str = JUDGES[0], text: str = '') -> float:
    """Percentage of the key points that the answers cover: mean over the questions."""
    return 100 * statistics.fmean(statistics.fmean(r.marks[turn, i, form, judge]['covered']) for i in ids(r, ROUNDS[turn][0], text))


def compare(r, turn: int, first: str, second: str, judge: str = JUDGES[0]) -> dict:
    """Difference of `covered`: 95 % interval (t distribution), and exact two-sided permutation test over the questions."""
    use = ids(r, ROUNDS[turn][0])
    if len(use) != QUESTIONS:
        raise ValueError('T95 is for %d questions, not for %d' % (QUESTIONS, len(use)))
    common = math.lcm(*(len(r.broad[i]['key_points']) for i in use))
    d = [(sum(r.marks[turn, i, first, judge]['covered']) - sum(r.marks[turn, i, second, judge]['covered'])) * common // len(r.broad[i]['key_points']) for i in use]
    middle, half = statistics.fmean(d), T95 * statistics.stdev(d) / math.sqrt(len(d))
    return dict(points=100 * middle / common, low=100 * (middle - half) / common, high=100 * (middle + half) / common, p=sign_flips([x for x in d if x]))


SAID = {
    'wholeset': 'For these %(n)d questions, %(points)d key points of complete answers had been written down beforehand',
    'wholekv': 'TAT-KV covered %(kv).1f percentage points more of the key points than the text of the 8 windows alone in an empty context (95%% CI %(kv_low).1f to %(kv_high).1f, p %(kv_p)s; second judge: %(kv_second).1f)',
    'wholefetch': 'Compared with the same prompt in the open session without the fetched KV, it was %(fetch).1f points (95%% CI %(fetch_low).1f to %(fetch_high).1f, p %(fetch_p)s; second judge: %(fetch_second).1f)',
    'wholerag': 'In the first set, plain RAG with the text of all 64 windows covered %(rag).1f points more than TAT-KV (95%% CI %(rag_low).1f to %(rag_high).1f, p %(rag_p)s; second judge: %(rag_second).1f)',
    'wholeagain': 'In the second set, it covered %(again).1f points more (95%% CI %(again_low).1f to %(again_high).1f, p %(again_p)s; second judge: %(again_second).1f)',
    'wholewrong': 'TAT-KV also made more statements that contradict the key points: %(wrong_kv_first)d and %(wrong_kv_second)d in the first set (first and second judge), plain RAG %(wrong_rag_first)d and %(wrong_rag_second)d; in the second set %(wrong_kv2_first)d and %(wrong_kv2_second)d, plain RAG %(wrong_rag2_first)d and %(wrong_rag2_second)d',
    'wholeseparators': 'separators alone instead of raw tokens (%(separators)+.1f points, 95%% CI %(separators_low)+.1f to %(separators_high)+.1f, p %(separators_p)s; second judge: %(separators_second)+.1f)',
    'wholeholm': 'After the correction for these four comparisons (Holm), only step 4 was clear (p %(long3_holm_p)s; step 1: p %(place3_holm_p)s)',
    'wholefirst': 'In the first set, step 2 was the largest one (%(marks1)+.1f points, p %(marks1_p)s; second judge: %(marks1_second)+.1f, p %(marks1_second_p)s)',
    'wholesecond': 'In the second set, no difference could be shown for it (%(marks3)+.1f points, p %(marks3_p)s)',
    'wholehead': 'The same holds for the headings inside the message (rows of the first table): plain RAG with all of them covered %(head).1f points more than with those of the 8 best windows only (95%% CI %(head_low).1f to %(head_high).1f, p %(head_p)s; second judge: %(head_second).1f)',
    'wholekvagain': 'In the second set (a later marking, described below), no gain over the text of the 8 windows alone in an empty context could be shown: %(kvagain)+.1f points (95%% CI %(kvagain_low)+.1f to %(kvagain_high)+.1f, p %(kvagain_p)s; second judge: %(kvagain_second)+.1f)',
    'wholelong': 'In the second set, step 4 was the largest one (%(long3)+.1f points, p %(long3_p)s; second judge: %(long3_second)+.1f, p %(long3_second_p)s); in the first, no difference could be shown for it (%(long1)+.1f points, p %(long1_p)s)',
    'wholelimit': 'the answers of TAT-KV covered %(share_kv).0f%% and %(share_kv2).0f%% of the key points, those of plain RAG %(share_rag).0f%% and %(share_rag2).0f%%',
}


def measure(r) -> tuple:
    """(table for README.md, sentences of README.md by name)."""
    wrong = lambda turn, form, judge: sum(r.marks[turn, i, form, judge]['wrong_statements'] for i in ids(r, ROUNDS[turn][0]))
    table = ['| Key points covered (mean over the questions) | First judge | First judge, only %s | First judge, only %s | Second judge | Wrong statements, total (first / second judge) |' % tuple('%s (%s tokens)' % (t.replace('_', ' '), format(n, ',')) for t, (n, _) in TEXTS.items()), '|---|---:|---:|---:|---:|---:|']
    for turn, title in ((1, 'First set'), (2, 'Second set')):
        table.append(row('**%s**' % title, [''] * 5))
        table += [row(LABELS[f], ['%.0f%%' % covered(r, turn, f)] + ['%.0f%%' % covered(r, turn, f, text=t) for t in TEXTS] + ['%.0f%%' % covered(r, turn, f, JUDGES[1]), '%d / %d' % tuple(wrong(turn, f, j) for j in JUDGES)]) for f in ROUNDS[turn][1] if f in LABELS]
    both = {pair: [compare(r, *pair, judge) for judge in JUDGES] for pair in [(2, 'text_64', 'text_64_fewer_headings'), (1, 'kv_64_and_text_8', 'text_8_session_open'), *(p for _, p in MAIN)] + [p for _, *pairs in STEPS for p in pairs]}
    steps = ['| Difference in key points covered, in percentage points (95% CI) | First set | Second judge | Second set | Second judge |', '|---|---:|---:|---:|---:|']
    steps += [row(label, [cell for p in pairs for cell in ('%+.1f (%+.1f to %+.1f)' % tuple(both[p][0][k] for k in ('points', 'low', 'high')), '%+.1f' % both[p][1]['points'])]) for label, *pairs in STEPS]
    numbers = dict(n=len(r.broad), points=sum(len(q['key_points']) for q in r.broad.values()))
    for name, turn, form in (('kv', 1, 'kv_64_and_text_8'), ('rag', 1, 'text_64'), ('kv2', 2, 'kv_64_and_text_8'), ('rag2', 2, 'text_64')):
        numbers |= {'share_' + name: covered(r, turn, form), **{'wrong_%s_%s' % (name, j): wrong(turn, form, j) for j in JUDGES}}
    # Is the difference clear? (None: README.md does not say so.) Then round and forms as in STEPS. Only differences that are given without their sign must be positive
    pairs = dict(fetch=(True, 1, 'kv_64_and_text_8', 'text_8_session_open'), head=(False, 2, 'text_64', 'text_64_fewer_headings'), separators=(False, *MAIN[1][1]))
    for names, clear, (_, *two) in zip((('rag', 'again'), ('place1', 'place3'), ('marks1', 'marks3'), ('restore1', 'restore3'), ('long1', 'long3'), ('kv', 'kvagain')), ((True, True), (None, None), (True, False), (False, False), (False, True), (True, False)), STEPS):
        pairs |= {name: (c, *p) for name, c, p in zip(names, clear, two)}
    for name, (clear, *pair) in pairs.items():
        x, y = both[tuple(pair)]
        if (min(x['points'], y['points']) <= 0 and name in ('fetch', 'head', 'rag', 'again', 'marks1', 'long3', 'kv')) or clear not in (None, x['p'] < 0.05) or (clear is False and y['p'] < 0.05):
            r.problems.append('%s: the questions do not read as described' % NAME)
        numbers |= {name: x['points'], name + '_low': x['low'], name + '_high': x['high'], name + '_p': x['p'], name + '_second': y['points'], name + '_second_p': y['p']}
    if any(numbers[top + j] <= max(numbers[name + top[-1] + j] for name in ('place', 'marks', 'restore', 'long') if name + top[-1] != top) for top in ('marks1', 'long3') for j in ('', '_second')):
        r.problems.append('%s: the steps are not as large as described' % NAME)
    if any(numbers['wrong_kv%s_%s' % (n, j)] <= numbers['wrong_rag%s_%s' % (n, j)] for n in ('', '2') for j in JUDGES):
        r.problems.append('%s: the wrong statements are not as described' % NAME)
    adjusted = dict(zip((name for name, _ in MAIN), holm([both[pair][0]['p'] for _, pair in MAIN])))
    if {name for name, p in adjusted.items() if p < 0.05} != {'long3'}:
        r.problems.append('%s: the corrected comparisons are not as described' % NAME)
    numbers |= {name + '_holm_p': p for name, p in adjusted.items()}
    for name in [name + end for name in pairs for end in ('_p', '_second_p')] + [name + '_holm_p' for name in adjusted]:
        numbers[name] = '< 0.001' if numbers[name] < 0.001 else '= %.3f' % numbers[name]
    return {'whole': table, 'steps': steps}, {name: s % numbers for name, s in SAID.items()}