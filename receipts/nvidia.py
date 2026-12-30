"""The run on an NVIDIA card: one machine, one short text, three questions. It shows that the program works there, and nothing about accuracy or long contexts."""
from __future__ import annotations

from speed_test import HASH
from stats import TOKEN_BYTES, load, row

NAME = 'runs/8128-nvidia-l4.json'
PAGE = 64          # tokens
FORMS = {'no_drafting': (0, 0), 'defaults': (4, 0.2)}          # drafted tokens, ratio for relaxed acceptance
EXPECTED = {'What is the new code word for the lamp room?': 'amber kettle', 'What name did the dock workers give the brown dog?': 'biscuit',
            'Where does the spare key of the clock tower hang now?': 'map of fernport'}


def check(r) -> None:
    """Loads the record into r.nvidia and adds everything that does not fit to r.problems."""
    j = r.nvidia = load(NAME)
    say = lambda text: r.problems.append('%s: %s' % (NAME, text))
    machine, room, first, runs, table = j['machine'], j['geometry'], j['prefill'], j['sessions'], r.unique(NAME, 'answers', lambda x: (x['question'], x['form']))
    r.same(NAME, table, {(i, form) for i in EXPECTED for form in FORMS})
    if machine.get('card') != 'NVIDIA L4' or 'cuda-' not in machine['llama_cpp_package'] or not {'libllama.so', 'libggml-cuda.so'} <= {f['name'] for f in j['libraries']} or not all(HASH.fullmatch(f['sha256']) for f in j['libraries']):
        say('the machine or the libraries are not described')
    if any(x['passed'] != x['of'] or x['of'] < 15 for x in j['self_tests'].values()) or set(j['self_tests']) != {'engine', 'file_functions'}:
        say('a self-test failed or is missing')
    if first['tokens'] != 8128 or not abs(first['tokens'] - first['tokens_per_second'] * first['read_seconds']) < 0.1 or any(x['kv_bytes'] != room['ctx'] * TOKEN_BYTES for x in (first, *runs.values())):
        say('length, throughput or KV size do not fit')
    if first['evicted_pages'] != first['tokens'] // PAGE - room['pool_pages'] - room['window_pages']:
        say('other pages left the VRAM than the settings say')
    r.same(NAME, runs, FORMS)
    for form, x in runs.items():
        if (x['draft'], x['accept']) != FORMS.get(form):
            say('other settings than described: %s' % form)
        if x['reopened_state_checked'] is not True or x['states_checked_after_answers'] != len(EXPECTED) or any(x[k] != first[k] or not HASH.fullmatch(x[k]) for k in ('pages_sha256', 'recurrent_sha256')):
            say('the reopened session is not the saved one: %s' % form)
    if any(not 4096 < x['vram_peak_mib'] < machine['vram_mib'] for x in (first, *runs.values())):
        say('the peak of the VRAM is not usable')
    for key, x in table.items():
        start, end = x['first_word_seconds'], x['seconds']['total']
        if x['expected'] != EXPECTED.get(x['question']) or x['right'] is not (x['expected'] in x['text'].lower()) or x['stop_reason'] != 'eog' or not x['seconds']['copy'] > 0 or type(x['n_generated']) is not int or not 2 <= x['n_generated'] <= 64 or not 0 < start < end <= x['whole_seconds'] + 0.01:
            say('no usable answer, or scored differently: %s %s' % key)


def measure(r) -> tuple:
    """(table for README.md, sentences of README.md by name)."""
    j, m, first, room = r.nvidia, r.nvidia['machine'], r.nvidia['prefill'], r.nvidia['geometry']
    gb = round(m['vram_mib'] * 2 ** 20 / 10 ** 9)
    span = lambda rows, value: '%.1f–%.1f s' % (min(map(value, rows)), max(map(value, rows)))
    rows = {form: [x for x in j['answers'] if x['form'] == form] for form in FORMS}
    gib = lambda x: '%.1f GiB' % (x['vram_peak_mib'] / 1024)
    lengths = [x['n_generated'] for x in j['answers']]
    table = [
        '| One run on an NVIDIA L4 (%d GB), text of %s tokens | Prefill | `ask --draft 0` | `ask`, defaults |' % (gb, format(first['tokens'], ',')),
        '|---|---:|---:|---:|',
        row('Right answers', ['–'] + ['%d of %d' % (sum(x['right'] for x in rows[f]), len(rows[f])) for f in FORMS]),
        row('Time in the engine', ['%.1f s (%.0f tok/s)' % (first['read_seconds'], first['tokens_per_second'])] + ['%s per question' % span(rows[f], lambda x: x['seconds']['total']) for f in FORMS]),
        row('Whole time, asked without a pause', ['–'] + ['%s per question' % span(rows[f], lambda x: x['whole_seconds']) for f in FORMS]),
        row('Peak VRAM (whole card)', [gib(first)] + [gib(j['sessions'][f]) for f in FORMS]),
        row('Reopened session identical to the saved one', ['–'] + ['yes' if j['sessions'][f]['reopened_state_checked'] else 'no' for f in FORMS]),
    ]
    said = {
        'nvidia': 'on a rented machine with an NVIDIA L4 (%d GB, driver %s, %s, %s, CUDA %s package)' % (gb, m['driver'], m['system'], m['compiler'], m['llama_cpp_package'].split('cuda-')[1].split('-')[0]),
        'nvidialength': 'The answers have only %d to %d tokens' % (min(lengths), max(lengths)),
        'nvidiaroom': 'The session was a small one: %d page slots and a window of %d pages, so that %d of the %d pages had to leave the VRAM' % (room['pool_pages'], room['window_pages'], first['evicted_pages'], first['tokens'] // PAGE),
        'nvidiadisk': 'The `%s` file system of the container in the check allows it' % m['file_system'],
    }
    return {'nvidia': table}, said
