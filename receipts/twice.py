"""The message of `ask` given twice (the default since v0.2.2): questions about several places, and the check of the published build.

The message is the text windows, the instruction and the question. Given twice, all of it is repeated once more, without any change.
"""
from __future__ import annotations

import math
import statistics

import mark
import mark_list
from speed_test import FAR, HASH, LENGTH, NEAR, rate
from stats import load, row, two_sided

NAME, LATEST, PACKAGE = 'runs/1048576-twice.json', 'runs/1048576-release-022.json', 'runs/1048576-release-022-package.json'
FRESH, PAGES, SHOWN = 35, 16384, 80      # new questions, pages of 64 tokens in the text, characters kept of a longer answer
FORMS = {('ask', '208'): '`tatkv ask` (BM25), 208 page slots', ('evidence_text', '208'): 'TAT-KV, only the text of the evidence, 208 page slots', ('ask', '512'): '`tatkv ask` (BM25), 512 page slots',
         ('evidence_text', '512'): 'TAT-KV, only the text of the evidence, 512 page slots', ('rag_8', 'llama-server'): 'Plain RAG, text of 8 windows (BM25)', ('evidence_text', 'llama-server'): '`llama-server`, empty context, only the text of the evidence'}
FRESH_FORMS = {('ask', '208', 1), ('ask', '208', 2), ('evidence_text', '208', 1), ('evidence_text', '208', 2), ('rag_8', 'llama-server', 2), ('evidence_text', 'llama-server', 2)}


def release(r, name: str, build: str) -> tuple:
    """(short answers, long texts) of one check of the published build. Adds everything that does not fit to r.problems."""
    latest = load(name)
    short, long = r.unique(name, 'answers', lambda x: x['question']), r.unique(name, 'texts', lambda x: (x['question'], x['times']))
    r.same(name, short, r.ids(*FAR, *NEAR))
    r.same(name, long, {(i, times) for i in r.topics[3] for times in (1, 2)})
    if latest['dll_manifest_sha256'] != r.builds[build]['dll_manifest_sha256'] or latest['engine_sha256'] != r.later['engine_sha256'] or not 0 < latest['vram_peak_gib'] < 16:
        r.problems.append('%s: another build than described' % name)
    in_order = lambda x: 0 < x['first_word_seconds'] <= x['seconds']['total'] <= x.get('whole_seconds', math.inf) and (x['n_generated'] == 1 or x['first_word_seconds'] < x['seconds']['total'])
    for i, x in short.items():
        if i not in r.questions or '\n' in x['text'] or type(x['n_generated']) is not int or not 1 <= x['n_generated'] <= 32 or x['right'] is not bool(mark.right(mark.first_line(x['text']), r.questions[i]['expected'])) or 'whole_seconds' not in x or not in_order(x):
            r.problems.append('%s: no usable answer, or scored differently: %s' % (name, i))
    for key, x in long.items():
        if type(x['n_generated']) is not int or not LENGTH / 2 <= x['n_generated'] <= LENGTH or type(x['repeating']) is not bool or not HASH.fullmatch(x['text_sha256']) or not in_order(x):
            r.problems.append('%s: no usable record: %s' % (name, key))
    if len({x['text_sha256'] for x in long.values()}) != len(long):
        r.problems.append('%s: two long texts are the same' % name)
    return short, long


def check(r) -> None:
    """Loads the records into r.unseen, r.twice, r.latest_short, r.latest_long and r.package_short, r.package_long, and adds everything that does not fit to r.problems."""
    main = [i for i, q in r.places.items() if q['part'] == 'main']
    r.unseen, before = r.unique(NAME, 'fresh_questions', lambda q: q['id']), {**r.questions, **r.places}
    if len(r.unseen) != FRESH or set(r.unseen) & set(before) or len({q['question'].strip() for q in [*r.unseen.values(), *before.values()]}) != len({q['question'].strip() for q in before.values()}) + FRESH \
            or any(not q['question'].strip() or not isinstance(q['expected'], list) or not q['expected'] or any(not isinstance(e, str) or not e.strip() for e in q['expected']) or type(q['in_order']) is not bool
                   or not q['pages'] or q['pages'] != sorted(set(q['pages'])) or any(type(p) is not int or not 0 <= p < PAGES for p in q['pages']) for q in r.unseen.values()):
        r.problems.append('%s: the new questions are not usable, or were used before' % NAME)
    r.twice = r.unique(NAME, 'answers', lambda x: (x['question'], x['form'], x['setting'], x['times']))
    if not HASH.fullmatch(load(NAME)['engine_sha256']):
        r.problems.append('%s: the engine is not named' % NAME)
    r.same(NAME, r.twice, {(i, *form, times) for i in main for form in FORMS for times in (1, 2)} | {(i, *form) for i in r.unseen for form in FRESH_FORMS})
    for (i, *form), x in r.twice.items():
        q, ours = r.places.get(i) or r.unseen.get(i), form[1] != 'llama-server'
        if not q or not isinstance(x.get('text'), str) or '\n' in x['text'] or x.get('right') is not mark_list.right(x['text'], q['expected'], q['in_order']) \
                or ours is not ('n_prompt' in x) or (ours and (type(x['n_prompt']) is not int or not x['first_token_seconds'] > 0)) or ('cut' in x and (x['cut'] is not True or len(x['text']) != SHOWN)):
            r.problems.append('%s: no usable answer, or scored differently: %s %s' % (NAME, i, form))
    r.latest_short, r.latest_long = release(r, LATEST, 'patched')
    r.package_short, r.package_long = release(r, PACKAGE, 'unmodified')
    # the second message is the first one again: twice the tokens, except for a constant number around the messages
    pairs = [(x['n_prompt'], r.twice[i, form, setting, 2]['n_prompt']) for (i, form, setting, times), x in r.twice.items() if times == 1 and 'n_prompt' in x and (i, form, setting, 2) in r.twice]
    pairs += [(r.release[i, 'patched']['n_prompt'], x['n_prompt']) for i, x in r.latest_short.items() if (i, 'patched') in r.release]
    pairs += [(r.release[i, 'patched']['n_prompt'], x['n_prompt']) for i, x in r.package_short.items() if (i, 'patched') in r.release]
    for texts in (r.latest_long, r.package_long):
        pairs += [(x['n_prompt'], texts[i, 2]['n_prompt']) for (i, times), x in texts.items() if times == 1 and (i, 2) in texts]
    same = [(x['n_prompt'], r.twice[i, form, '512', times]['n_prompt']) for (i, form, setting, times), x in r.twice.items() if setting == '208' and (i, form, '512', times) in r.twice]      # other page slots, same prompt
    same += [(ours[key]['n_prompt'], x['n_prompt']) for ours, theirs in ((r.latest_short, r.package_short), (r.latest_long, r.package_long)) for key, x in theirs.items() if key in ours]
    if len({2 * once - twice for once, twice in pairs}) != 1 or any(not 0 < once < twice for once, twice in pairs) or any(a != b for a, b in same):
        r.problems.append('%s, %s, %s: a prompt is not the message once and twice' % (NAME, LATEST, PACKAGE))


def chance(p: float) -> str:
    return 'p < 0.0001' if p < 0.0001 else 'p = %.4f' % p


SAID = {
    'twice': 'With the message once, `tatkv ask` answered %(ask_once)d of the %(n)d questions with evidence in several places correctly, and %(ask_twice)d with the message twice (two-sided sign test, %(p_ask)s); from only the text of the evidence it was %(read_once)d and %(read_twice)d (%(p_read)s)',
    'twicefresh': 'On %(fresh)d more questions that had not been used in any run before, `tatkv ask` went from %(fresh_ask_once)d to %(fresh_ask_twice)d, and with only the text of the evidence it was %(fresh_read_once)d and %(fresh_read_twice)d; plain RAG with the message twice got %(fresh_rag)d',
    'twicegap': 'The same change also helps without a long context, so the gap stays: `llama-server` went from %(server_once)d to %(server_twice)d with the text of the evidence',
    'twiceslots': 'Slots without a fetched page keep the most recent pages of the text, so their number matters without fetched KV, too. With the message once and only the text of the evidence, the 208 page slots of v0.2 were worse than the 512 of v0.1 (%(read_once)d instead of %(read_once_512)d right, %(p_slots)s; `tatkv ask`: %(ask_once)d and %(ask_once_512)d). With the message twice, this loss was not seen (%(read_twice)d and %(read_twice_512)d; `tatkv ask`: %(ask_twice)d and %(ask_twice_512)d)',
    'twicerag': 'Plain RAG with the message twice got %(rag_twice)d; no difference to `ask` could be shown (%(rag_only)d right only with plain RAG, %(ask_only)d only with `ask`, %(p_rag)s)',
    'twicelimit': 'With the text of 8 windows and the message twice on both sides, it was %(ask_twice)d for TAT-KV and %(rag_twice)d for plain RAG, again without a significant difference',
    'twicecheck': 'With the defaults of v0.2.2, %(far)d of the %(far_of)d far and %(near)d of the %(near_of)d near questions were right (with v0.2: %(far_before)d and %(near_before)d), and %(stuck)s of the 24 long texts got stuck in a repetition loop',
    'twicepackage': 'With the release package instead of the patched build, it was %(package_far)d and %(package_near)d, and %(package_stuck)s of the 24 long texts got stuck',
    'twicecost': 'The prompt is almost twice as long: the first token came after %(first_twice).1f s instead of %(first_once).1f s (medians), and a short question took %(whole_twice).1f s instead of %(whole_once).1f s',
    'twicehead': 'With the message twice, %(ask_twice)d instead of %(ask_once)d of %(n)d questions with evidence in several places were right, and %(far)d of %(far_of)d with evidence in one place. Plain RAG gains as well (%(rag_twice)d instead of %(rag_once)d of the %(n)d), so this is no advantage over it. The first token of these short answers came after %(first_twice).1f s instead of %(first_once).1f s (medians, without the search); long texts were written at %(speed_twice).0f tok/s',
    'twicespeed': 'The 24 long texts were written at %(speed_twice).1f tok/s with the message twice and at %(speed_once).1f tok/s with the message once',
}


def measure(r) -> tuple:
    """(table for README.md, sentences of README.md by name)."""
    main = [i for i, q in r.places.items() if q['part'] == 'main']
    rows = lambda form, setting, times, ids=main: [r.twice[i, form, setting, times] for i in ids]
    count = lambda xs: sum(x['right'] for x in xs)
    table = ['| 1,048,576 tokens, %d questions with evidence in 2 to 5 places | Message once | Message twice | Right only once / only twice | Two-sided sign test, uncorrected |' % len(main), '|---|---:|---:|---:|---:|']
    p = {}
    for form, name in FORMS.items():
        once, twice = (rows(*form, times) for times in (1, 2))
        only_once, only_twice, p[form] = two_sided(once, twice)
        table.append(row('**%s** (default)' % name if form == ('ask', '208') else name, ['%d (%.0f%%)' % (count(xs), 100 * count(xs) / len(xs)) for xs in (once, twice)] + ['%d / %d' % (only_once, only_twice), chance(p[form])]))
        if count(twice) <= count(once):
            r.problems.append('%s: the message twice does not help as described' % NAME)
    ask_only, rag_only, p_rag = two_sided(rows('ask', '208', 2), rows('rag_8', 'llama-server', 2))
    if max(p['ask', '208'], p['evidence_text', '208']) >= 0.05 or p_rag < 0.05:
        r.problems.append('%s: the questions do not read as described' % NAME)
    p_slots = two_sided(rows('evidence_text', '512', 1), rows('evidence_text', '208', 1))[2]
    if p_slots >= 0.05 or count(rows('evidence_text', '208', 1)) >= count(rows('evidence_text', '512', 1)) or any(count(rows(form, '208', 2)) < count(rows(form, '512', 2)) for form in ('ask', 'evidence_text')):
        r.problems.append('%s: the page slots do not read as described' % NAME)
    if p['evidence_text', 'llama-server'] >= 0.05 or any(count(rows('evidence_text', 'llama-server', times)) <= count(rows('evidence_text', '208', times)) for times in (1, 2)):
        r.problems.append('%s: the gap to an empty context does not read as described' % NAME)
    fresh = lambda form, times, setting='208': count(rows(form, setting, times, r.unseen))
    if any(fresh(form, 2) <= fresh(form, 1) for form in ('ask', 'evidence_text')):
        r.problems.append('%s: the message twice does not help on the new questions as described' % NAME)
    if any(x['repeating'] for x in [*r.latest_long.values(), *r.package_long.values()]):
        r.problems.append('%s, %s: long texts got stuck, but the speed is described as that of all of them' % (LATEST, PACKAGE))
    far, near = ([r.latest_short[i] for i in r.ids(*sets)] for sets in (FAR, NEAR))
    far_before, near_before = ([r.release[i, 'patched'] for i in r.ids(*sets)] for sets in (FAR, NEAR))
    before = far_before + near_before
    stuck = {i for (i, times), x in r.latest_long.items() if times == 2 and x['repeating']}
    package = [[r.package_short[i] for i in r.ids(*sets)] for sets in (FAR, NEAR)]
    package_stuck = {i for (i, times), x in r.package_long.items() if times == 2 and x['repeating']}
    speed = lambda times: rate([x for (i, t), x in r.latest_long.items() if t == times and not x['repeating']])
    middle = lambda xs, key: statistics.median(x[key] for x in xs)
    numbers = dict(n=len(main), ask_once=count(rows('ask', '208', 1)), ask_twice=count(rows('ask', '208', 2)), read_once=count(rows('evidence_text', '208', 1)), read_twice=count(rows('evidence_text', '208', 2)), p_ask=chance(p['ask', '208']), p_read=chance(p['evidence_text', '208']),
                   read_once_512=count(rows('evidence_text', '512', 1)), read_twice_512=count(rows('evidence_text', '512', 2)), p_slots=chance(p_slots),
                   fresh=FRESH, fresh_ask_once=fresh('ask', 1), fresh_ask_twice=fresh('ask', 2), fresh_read_once=fresh('evidence_text', 1), fresh_read_twice=fresh('evidence_text', 2), fresh_rag=fresh('rag_8', 2, 'llama-server'),
                   ask_once_512=count(rows('ask', '512', 1)), ask_twice_512=count(rows('ask', '512', 2)), rag_once=count(rows('rag_8', 'llama-server', 1)), server_once=count(rows('evidence_text', 'llama-server', 1)), server_twice=count(rows('evidence_text', 'llama-server', 2)), rag_twice=count(rows('rag_8', 'llama-server', 2)), rag_only=rag_only, ask_only=ask_only,
                   p_rag=chance(p_rag), far=count(far), far_of=len(far), near=count(near), near_of=len(near), far_before=count(far_before), near_before=count(near_before), stuck=len(stuck) or 'none', package_far=count(package[0]), package_near=count(package[1]), package_stuck=len(package_stuck) or 'none', first_twice=middle(far + near, 'first_word_seconds'), first_once=middle(before, 'first_word_seconds'),
                   whole_twice=middle(far + near, 'whole_seconds'), whole_once=middle(before, 'whole_seconds'), speed_twice=speed(2), speed_once=speed(1))
    return {'twice': table}, {name: s % numbers for name, s in SAID.items()}
