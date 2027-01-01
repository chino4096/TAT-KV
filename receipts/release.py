"""The published build: an engine built with the steps in README.md. The questions of the speed tests went through `tatkv ask`, their long texts did not: they were written without its stop at the first line break.

patched:     llama.cpp built from the source of the release, with the patch in llama.cpp-patch. The long texts were written twice.
unmodified:  the release package of llama.cpp. The long texts were written once, and those of the second speed test once more with the settings of v0.1.

All of this was done twice. In the first run, the engine chose the next token with a slow loop; its long texts are kept as texts_first.

v0.2.1 changed the engine for Linux and NVIDIA. Its Windows engine repeated the check with the release package.

The prefill of a shorter text was timed with these two builds and with our own build, which was used for most measurements.
"""
from __future__ import annotations

import statistics

import mark
from speed_test import DEFAULT, FAR, HASH, LENGTH, NEAR, rate
from stats import OWN_BUILD, load, row

RELEASE, PREFILL, LATER = 'runs/1048576-release.json', 'runs/prefill-builds.json', 'runs/1048576-release-021.json'
BUILDS = {'patched': (1, 2), 'unmodified': (1,)}


def check(r) -> None:
    """Loads the records into r.builds, r.release, r.release_long, r.release_v01 and r.prefill, and adds everything that does not fit to r.problems."""
    r.builds = load(RELEASE)['builds']
    r.release = r.unique(RELEASE, 'answers', lambda x: (x['question'], x['build']))
    r.same(RELEASE, r.release, {(i, build) for i in r.ids(*FAR, *NEAR) for build in BUILDS})
    r.release_long = r.unique(RELEASE, 'texts', lambda x: (x['question'], x['build'], x['time']))
    r.same(RELEASE, r.release_long, {(i, build, time) for i in r.topics[3] for build, times in BUILDS.items() for time in times})
    r.release_v01 = r.unique(RELEASE, 'texts_v01', lambda x: x['question'])
    r.same(RELEASE, r.release_v01, r.topics[2])
    r.release_first = r.unique(RELEASE, 'texts_first', lambda x: (x['question'], x['build'], x['time']))
    r.same(RELEASE, r.release_first, set(r.release_long))
    if any(x['text_sha256'] != r.release_long.get(key, x)['text_sha256'] or x['n_generated'] != r.release_long.get(key, x)['n_generated'] for key, x in r.release_first.items()):
        r.problems.append('%s: the first run wrote other texts' % RELEASE)
    if set(r.builds) != set(BUILDS) or any(not 0 < b['vram_peak_gib'] < 16 or not HASH.fullmatch(b['dll_manifest_sha256']) or not HASH.fullmatch(b['engine_sha256']) for b in r.builds.values()) \
            or len({b['engine_sha256'] for b in r.builds.values()}) != 1 or len({b['dll_manifest_sha256'] for b in r.builds.values()}) != len(BUILDS):
        r.problems.append('%s: the builds are not described' % RELEASE)
    for (i, build), x in r.release.items():
        text, n, before = x.get('text'), x.get('n_generated'), r.short.get((i, DEFAULT), {})
        if i not in r.questions or not isinstance(text, str) or '\n' in text or type(n) is not int or not 1 <= n <= 32 or x.get('right') is not bool(mark.right(mark.first_line(text), r.questions[i]['expected'])) \
                or type(x.get('same_prompt')) is not bool or x['same_prompt'] is not r.release.get((i, 'patched'), x)['same_prompt'] or (x['same_prompt'] and x['n_prompt'] != before.get('n_prompt')) \
                or not in_order(x) or not x['seconds']['total'] <= x.get('whole_seconds', 0) + 0.01:
            r.problems.append('%s: no usable answer, or scored differently: %s %s' % (RELEASE, i, build))
    for key, x in [*r.release_long.items(), *r.release_v01.items(), *r.release_first.items()]:
        if type(x.get('n_generated')) is not int or not LENGTH / 2 <= x['n_generated'] <= LENGTH or type(x.get('repeating')) is not bool or not HASH.fullmatch(str(x.get('text_sha256'))) or not in_order(x):
            r.problems.append('%s: no usable record: %s' % (RELEASE, key))
    if any(x.get('mtp') for x in r.release_v01.values()):
        r.problems.append('%s: tokens were drafted with the settings of v0.1' % RELEASE)
    r.prefill = load(PREFILL)['builds']
    libraries = dict(own=OWN_BUILD, release=r.builds['unmodified']['dll_manifest_sha256'], patched=r.builds['patched']['dll_manifest_sha256'])
    if set(r.prefill) != set(libraries) or len({(x['tokens'], x['tokens_sha256'], x['engine_sha256']) for x in r.prefill.values()}) != 1 \
            or any(abs(x['tokens'] / x['read_seconds'] - x['tokens_per_second']) > 0.01 or x['dll_manifest_sha256'] != libraries.get(build) for build, x in r.prefill.items()):
        r.problems.append('%s: other builds or texts than described' % PREFILL)
    r.later = load(LATER)
    r.later_short, r.later_long = r.unique(LATER, 'answers', lambda x: x['question']), r.unique(LATER, 'texts', lambda x: x['question'])
    r.same(LATER, r.later_short, r.ids(*FAR, *NEAR))
    r.same(LATER, r.later_long, r.topics[3])
    if r.later['dll_manifest_sha256'] != libraries['release'] or not HASH.fullmatch(r.later['engine_sha256']) or r.later['engine_sha256'] == r.builds['unmodified']['engine_sha256'] or type(r.later['vram_peak_gib']) is not float or not 0 < r.later['vram_peak_gib'] < 16:
        r.problems.append('%s: another build than described' % LATER)
    for i, x in r.later_short.items():
        text, n, before = x.get('text'), x.get('n_generated'), r.release.get((i, 'unmodified'), {})
        if i not in r.questions or not isinstance(text, str) or '\n' in text or type(n) is not int or not 1 <= n <= 32 or x.get('right') is not bool(mark.right(mark.first_line(text), r.questions[i]['expected'])) \
                or x['n_prompt'] != before.get('n_prompt') or (text == before.get('text') and n != before['n_generated']) or not in_order(x):
            r.problems.append('%s: no usable answer, or scored differently: %s' % (LATER, i))
    for i, x in r.later_long.items():
        if type(x.get('n_generated')) is not int or not LENGTH / 2 <= x['n_generated'] <= LENGTH or type(x.get('repeating')) is not bool or not HASH.fullmatch(str(x.get('text_sha256'))) or not in_order(x):
            r.problems.append('%s: no usable record: %s' % (LATER, i))
    written = {}        # what was counted in a text must be the same wherever the same text was written
    for x in [*r.release_long.values(), *r.release_first.values(), *r.release_v01.values(), *r.later_long.values()]:
        if written.setdefault(x.get('text_sha256'), (x.get('n_generated'), x.get('repeating'))) != (x.get('n_generated'), x.get('repeating')):
            r.problems.append('%s, %s: the same text has another length, or repeats only in one record: %s' % (RELEASE, LATER, x['question']))


def in_order(x: dict) -> bool:
    start, end = x.get('first_word_seconds'), (x.get('seconds') or {}).get('total')
    return all(type(t) in (int, float) for t in (start, end)) and 0 < start <= end and (x['n_generated'] == 1 or start < end)


SAID = {
    'published': 'For %(other)d of the %(all)d questions the prompt differs from the third test, because `ask` also looks for text windows in the last 4,096 tokens',
    'publishedsame': 'With the patch, %(same)d of the other %(same_of)d answers and %(texts)d of the %(texts_of)d long texts were identical to the third test',
    'publishednear': 'there, %(near)d of the 24 were right with the patch and %(plain_near)d with the release package (last rows of the table), %(near_fewer)s with v0.1',
    'publishedplain': 'With the release package, which wrote every long text only once, %(plain_same)d of these %(same_of)d answers and %(plain_texts)d of the %(plain_texts_of)d long texts were identical. Other texts are expected here: without the patch, the NextN head drafts from the whole vocabulary instead of a part of it, and relaxed drafting keeps every draft that is likely enough',
    'publishedv01': 'With the settings of v0.1, the release package wrote the 24 long texts of the second speed test (below) at %(v01).1f tok/s and our own build at %(v01_own).1f tok/s; %(v01_same)d of the 24 texts were identical. Part of the difference is the newer engine: choosing a token took %(v01_sample).1f ms instead of %(v01_own_sample).1f ms. The rest, mostly llama.cpp, took %(v01_rest).1f ms per token with the release package and %(v01_own_rest).1f ms with our own build',
    'publishedwhole': 'a short question took %(whole).1f s (median) from the question to the end of the answer',
    'publishedfirst': 'This is the second run of the check. The first run gave the same texts, but only at %(first).1f tok/s with the patch and %(plain_first).1f tok/s with the release package: the engine is compiled for AVX2 here, and chose each token in a plain loop over the whole vocabulary, which took %(first_ms).1f ms; the engine of the third test used AVX-512. The published engine now picks vector code for the CPU at run time (%(now_ms).1f ms), and everything was measured again',
    'sameanswers': 'On Windows, the engine still computes the same: with the release package, %(later)d of the %(later_of)d short answers and %(later_long)d of the %(later_long_of)d long texts of the [check of v0.2](#speed-tests-since-v02) came out identical, at %(later_speed).1f tok/s (v0.2: %(later_before).1f)',
    'prefill': 'A text of %(tokens)s tokens was prefilled at %(prefill_own).0f tok/s with our own build and at %(prefill).0f tok/s with the release package, and the saved KV pages were %(alike)s',
    'prefillpatched': 'The prefill of a text of %(tokens)s tokens ran at %(prefill_patched).0f tok/s with the patched build and its switches, at %(prefill).0f tok/s with the release package, and at %(prefill_own).0f tok/s with our own build, which was compiled on the same PC as the patched one. Longer texts were not prefilled with the patch',
}


def choosing(texts: list) -> float:
    """Milliseconds of the CPU for choosing one token."""
    return 1000 * sum(x['seconds']['sample'] for x in texts) / sum(x['n_generated'] for x in texts)


def measure(r) -> tuple:
    """(numbers, rows for the table of the speed tests, sentences of README.md by name)."""
    numbers, rows = {}, []
    first = lambda text: text.split('\n')[0]
    for build, times in BUILDS.items():
        far, near = ([r.release[i, build] for i in r.ids(*sets)] for sets in (FAR, NEAR))
        texts = [r.release_long[i, build, t] for i in r.topics[3] for t in times]
        stuck = {x['question'] for x in texts if x['repeating']}
        speed, right = rate([x for x in texts if x['question'] not in stuck]), [sum(x['right'] for x in xs) for xs in (far, near)]
        rows.append(row('Check of the published build, defaults of v0.2', [{'patched': 'patched', 'unmodified': 'release package'}[build], '%.1f tok/s' % speed, '%d/%d' % (right[0], len(far)), '%d/%d' % (right[1], len(near)),
                                                              '%.2f s' % statistics.median(x['first_word_seconds'] for x in far + near), '%.2f GiB' % r.builds[build]['vram_peak_gib'], '%d of %d' % (len(stuck), len(r.topics[3]))]))
        same = [x for x in far + near if x['same_prompt']]
        numbers |= {(k if build == 'patched' else 'plain_' + k): v for k, v in dict(
            all=len(far + near), other=len(far + near) - len(same), same_of=len(same), same=sum(x['text'] == first(r.short[x['question'], DEFAULT]['text']) for x in same), whole=statistics.median(x['whole_seconds'] for x in far + near),
            texts_of=len(texts), texts=sum(x['text_sha256'] == r.long[x['question'], DEFAULT, 1]['text_sha256'] for x in texts), chart=(speed, right[0]), near=right[1],
            first=rate([r.release_first[i, build, t] for i in r.topics[3] for t in times if i not in stuck])).items()}
    own = {i: r.long[i, '512-later', 1] for i in r.topics[2]}
    good = [i for i in r.topics[2] if not own[i]['repeating'] and not r.release_v01[i]['repeating']]
    numbers['near_fewer'] = 'still fewer than' if max(numbers['near'], numbers['plain_near']) < sum(r.short[i, '512-later']['right'] for i in r.ids(*NEAR)) else 'not fewer than'
    v01, v01_own = [r.release_v01[i] for i in good], [own[i] for i in good]
    numbers |= dict(v01_sample=choosing(v01), v01_own_sample=choosing(v01_own), v01_rest=1000 / rate(v01) - choosing(v01), v01_own_rest=1000 / rate(v01_own) - choosing(v01_own),
                    first_ms=choosing([*r.release_first.values()]), now_ms=choosing([*r.release_long.values()]))
    good = [i for i, x in r.later_long.items() if not x['repeating'] and not r.release_long[i, 'unmodified', 1]['repeating']]
    numbers |= dict(later=sum(x['text'] == r.release[i, 'unmodified']['text'] for i, x in r.later_short.items()), later_of=len(r.later_short),
                    later_long=sum(x['text_sha256'] == r.release_long[i, 'unmodified', 1]['text_sha256'] for i, x in r.later_long.items()), later_long_of=len(r.later_long),
                    later_speed=rate([r.later_long[i] for i in good]), later_before=rate([r.release_long[i, 'unmodified', 1] for i in good]))
    a, b, c = (r.prefill[k] for k in ('own', 'release', 'patched'))
    numbers |= dict(v01=rate(v01), v01_own=rate(v01_own), v01_same=sum(x['text_sha256'] == own[i]['text_sha256'] for i, x in r.release_v01.items()),
                    tokens=format(a['tokens'], ','), prefill_own=a['tokens_per_second'], prefill=b['tokens_per_second'], prefill_patched=c['tokens_per_second'], alike='identical' if a['pages_sha256'] == b['pages_sha256'] else 'not bit-identical')
    return numbers, rows, {name: s % numbers for name, s in SAID.items()}
