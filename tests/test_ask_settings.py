"""Checks the settings that `tatkv read` and `tatkv ask` give to the engine. Needs numpy, but no model, no GPU and no engine.

    python tests/test_ask_settings.py
"""
import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tatkv import cli, engine as E, text as T  # noqa: E402

PAGES = 700
SAVED = dict(pool_pages=512, window_pages=64, scaffold_pages=58, ctx=40960, batch=128, chunk=2048)       # a session of version 0.1
started = []                    # the arguments of every engine that was started
asked = []                      # the page list of every question
prompts = []                    # the tokens of every question
warned = []                     # what the last run wrote to stderr
failed = []


def check(name: str, good: bool) -> None:
    print('%-6s %s' % ('ok' if good else 'FAILED', name))
    if not good:
        failed.append(name)


class FakeEngine:
    """Stands for the engine: writes down what it was started with, and answers every question with one line."""

    def __init__(self, config, arguments, log, stdin) -> None:
        started.append([str(a) for a in arguments])
        self.process = SimpleNamespace(returncode=0, poll=lambda: None, wait=lambda: 0)

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        pass

    def lines(self):
        return iter(())

    def written_bytes(self) -> int:
        return 0

    def wait_ready(self) -> None:
        pass

    def tokenize(self, text: str) -> list:
        return [1, 2, 3]

    def ask(self, name, prompt, pages, max_new, on_text, squeeze=False) -> dict:
        asked.append(pages)
        prompts.append(prompt)
        return dict(gen_text='apple\n', stop_reason='stop_string')


def write_model(path: Path, nextn_layers) -> None:
    """The header of a GGUF file: 256 tokens of one byte each and one for an empty line, and the number of NextN layers if one is given."""
    string = lambda s: struct.pack('<Q', len(s)) + s
    chars = {b: c for c, b in T._bytes_of_gpt2_char().items()}
    pairs = [(b'general.architecture', 8, string(b'qwen35')),
             (b'some.words', 9, struct.pack('<IQ', 8, 2) + string(b'a') + string(b'bc')), (b'some.numbers', 9, struct.pack('<IQ3i', 5, 3, 7, 8, 9))]
    if nextn_layers is not None:
        pairs.append((b'qwen35.nextn_predict_layers', 4, struct.pack('<I', nextn_layers)))
    pairs += [(b'tokenizer.ggml.model', 8, string(b'gpt2')),
              (b'tokenizer.ggml.tokens', 9, struct.pack('<IQ', 8, 257) + b''.join(string(chars[b].encode('utf-8')) for b in range(256)) + string((chars[10] * 2).encode('utf-8'))),
              (b'tokenizer.ggml.token_type', 9, struct.pack('<IQ', 5, 257) + struct.pack('<257i', *[1] * 257))]
    path.write_bytes(b'GGUF' + struct.pack('<IQQ', 3, 0, len(pairs)) + b''.join(string(k) + struct.pack('<I', kind) + v for k, kind, v in pairs))


def text_tokens() -> np.ndarray:
    """A text of 700 pages. In every group of nine pages, three in a row contain the word `apple`: the best windows do not overlap.
    `melon` is only on page 686, one of the last pages, which are always on the GPU."""
    pages = [('melon' if p == 686 else 'apple' if p % 9 in (4, 5, 6) else 'p%03d' % p).ljust(64, '.') for p in range(PAGES)]
    return np.frombuffer(''.join(pages).encode('ascii'), np.uint8).astype('<i4')


def write_session(folder: Path, geometry: dict) -> None:
    (folder / 'session').mkdir(parents=True)
    text_tokens().tofile(folder / 'session' / 'tokens.i32')
    info = dict(title='t', source='t.txt', tokens=PAGES * 64, text_tokens=PAGES * 64, language='en', geometry=geometry, version='0.1')
    (folder / 'book.json').write_text(json.dumps(info), 'utf-8')
    (folder / 'session' / 'session.json').write_text(json.dumps(dict(dll_manifest_sha256=hashlib.sha256(b'').hexdigest().upper())), 'ascii')       # the manifest of this test is empty


def run(*arguments: str) -> tuple:
    """(exit message or None, what was printed, the engine arguments or None)"""
    started.clear()
    asked.clear()
    prompts.clear()
    warned.clear()
    out, err = (io.TextIOWrapper(io.BytesIO(), encoding='utf-8') for _ in range(2))
    error = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main([str(a) for a in arguments])
        except SystemExit as e:
            error = str(e)
    out.seek(0)
    err.seek(0)
    warned.append(err.read())
    return error, out.read(), started[0] if started else None


def value(arguments: list, name: str):
    return arguments[arguments.index(name) + 1] if name in arguments else None


def main() -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    cli.Engine = FakeEngine
    cli.tokenize_file = lambda config, path: text_tokens().tolist()
    cli.shutil = SimpleNamespace(disk_usage=lambda p: SimpleNamespace(free=2 ** 40))
    sizes = lambda a: tuple(value(a, n) for n in ('--pool-pages', '--ctx', '--batch', '--session-shrink-pool', '--mtp-draft'))
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for name in ('engine.exe', 'manifest.json', cli.LLAMA):
            (t / name).write_bytes(b'')
        configs = {}
        for name, layers in dict(head=1, no_head=None, two_heads=2).items():
            write_model(t / (name + '.gguf'), layers)
            configs[name] = t / (name + '.json')
            configs[name].write_text(json.dumps(dict(engine='engine.exe', model=name + '.gguf', library_dir='.', manifest='manifest.json')), 'utf-8')
        old = t / 'old'
        write_session(old, SAVED)
        ask = lambda config, folder, *more: run('--config', configs[config], 'ask', folder, '-q', 'apple', '--json', *more)

        # a session of version 0.1, default settings
        error, printed, a = ask('head', old)
        check('208 slots, 21,504 cells and 4 drafted tokens by default', not error and sizes(a) == ('208', '21504', '128', '1', '4'))
        check('the saved session is opened with its own window and scaffold', not error and value(a, '--session-load') == str(old / 'session')
              and value(a, '--window-pages') == '64' and value(a, '--scaffold-file') == str(old / 'scaffold.tsv') and value(a, '--prefix') == str(PAGES * 64))
        check('the room for a question is the one that the cells allow', not error and value(a, '--ask-max-cells') == '4096')
        pages = [p for r in asked[0].split(',') for p in range(int(r.split('-')[0]), int(r.split('-')[-1]) + 1)] if asked else []
        check('as many places as fit into 208 slots: 49 of 64 when none of them overlap', len(pages) == 147 and bool(printed) and json.loads(printed)['places'] == 49)
        error, printed, a = ask('head', old, '--pool-pages', '256')
        check('256 slots hold all 64 places', not error and sizes(a) == ('256', '24576', '128', '1', '4') and json.loads(printed)['places'] == 64)

        # the best places again as text
        page = lambda p: text_tokens()[p * 64:(p + 1) * 64].tolist()
        error, _, a = ask('head', old)
        window = lambda k: page(9 * k + 4) + page(9 * k + 5) + page(9 * k + 6)
        best = sum([[256] * (k > 0) + window(k) for k in range(8)], []) + [1, 2, 3]                 # the best 8 places, with empty lines between them, and the question
        check('the best 8 places stand before the question as text, and both come twice', not error and prompts == [[256, 1, 2, 3] + best + [256] + best + [1, 2, 3]])
        error, _, a = ask('head', old, '--text-copies', '1')
        check('--text-copies 1: only once', not error and prompts == [[256, 1, 2, 3] + best + [1, 2, 3]])
        for n in ('0', '3'):
            error, _, a = ask('head', old, '--text-copies', n)
            check('--text-copies %s is refused' % n, a is None and '--text-copies must be' in (error or ''))
        room = cli.ASK_ROOM - len([256, 1, 2, 3] + best + [256] + best + [1, 2, 3])
        error, _, a = ask('head', old, '--max-new', room)
        check('%d new tokens just fit beside the text' % room, not error and len(prompts) == 1 and not warned[0])
        error, printed, a = ask('head', old, '--max-new', room + 1)
        check('one more does not: the question is not asked, and the message names the settings', a is not None and not prompts and not printed and all(x in warned[0] for x in ('--as-text', '--max-new', '--text-copies 1')))
        error, _, a = ask('head', old, '--max-new', room + 1, '--text-copies', '1')
        check('and it fits when the text comes once', not error and len(prompts) == 1)
        error, _, a = ask('head', old, '--as-text', '0')
        check('--as-text 0: only the question', not error and prompts == [[1, 2, 3]])
        error, _, a = run('--config', configs['head'], 'ask', old, '-q', 'melon', '--json', '--as-text', '1')
        held = {p for r in asked[0].split(',') for p in range(int(r.split('-')[0]), int(r.split('-')[-1]) + 1)} if asked else {686}
        last = page(684) + page(685) + page(686) + [1, 2, 3]
        check('the text places may lie in the last pages, whose KV needs no fetching', not error and prompts == [[256, 1, 2, 3] + last + [256] + last + [1, 2, 3]] and max(held) < PAGES - 64)
        error, _, a = ask('head', old, '--as-text', '-1')
        check('--as-text -1 is refused', a is None and '--as-text must be' in (error or ''))

        # drafting
        error, _, a = ask('head', old)
        check('drafts are copied when 3 tokens repeat, and kept from 0.2 of the best probability', not error and [value(a, x) for x in ('--mtp-lookup-min', '--mtp-accept-ratio')] == ['3', '0.2'])
        error, _, a = ask('head', old, '--accept', '0')
        check('--accept 0: only the best token is kept', not error and value(a, '--mtp-draft') == '4' and value(a, '--mtp-accept-ratio') is None)
        for x in ('-0.1', '1.5', 'nan'):
            error, _, a = ask('head', old, '--accept', x)
            check('--accept %s is refused' % x, a is None and '--accept must be' in (error or ''))
        error, _, a = ask('head', old, '--draft', '0')
        check('--draft 0: no drafting', not error and sizes(a) == ('208', '21504', '128', '1', None) and not any(x.startswith('--mtp') for x in a))
        error, _, a = ask('head', old, '--draft', '3')
        check('--draft 3', not error and value(a, '--mtp-draft') == '3')
        for n in ('-1', '9'):
            error, _, a = ask('head', old, '--draft', n)
            check('--draft %s is refused' % n, a is None and '--draft must be' in (error or ''))
        untouched = t / 'untouched'
        write_session(untouched, SAVED)
        for config, layers in (('no_head', 0), ('two_heads', 2)):
            error, _, a = ask(config, untouched)
            check('a model with %d NextN layers: refused before the engine starts, and the message names --draft 0' % layers,
                  a is None and '--draft 0' in (error or '') and 'this one has %d' % layers in error)
        check('a refused start leaves nothing behind', not (untouched / 'ask-log').exists())
        error, _, a = ask('no_head', old, '--draft', '0')
        check('a model without the head works with --draft 0', not error and a is not None and value(a, '--mtp-draft') is None)
        for tail, wanted in (('ERROR: MTP_INIT_FAIL: llama_init_from_model returned null for the NextN head', True), ('ERROR: SESSION_MISMATCH: batch saved=128 current=512', False)):
            (t / 'log.err').write_text('some line\n%s\n' % tail, 'utf-8')
            broken = E.Engine.__new__(E.Engine)
            broken.process, broken._log_path = SimpleNamespace(wait=lambda: 2), t / 'log.err'
            with open(t / 'log.err', 'ab') as broken._log:
                message = broken.failure()
            check('the engine ends with "%s...": %s' % (tail[7:27], 'the message names --draft 0' if wanted else 'no word about drafting'), tail in message and ('--draft 0' in message) == wanted)

        # a patched llama.cpp: a list of tokens to draft from, and the switches of its fast paths
        (t / 'fast').mkdir()
        (t / 'fast' / cli.LLAMA).write_bytes(b'...?llama_mtp_set_draft_vocab@@...')
        (t / 'fast' / 'manifest.json').write_bytes(b'{}')
        base = dict(engine='engine.exe', model='head.gguf', library_dir='fast', manifest='manifest.json')
        fast = lambda name, **more: configs.update({name: t / (name + '.json')}) or configs[name].write_text(json.dumps(dict(base, **more)), 'utf-8')
        fast('fast', environment=dict(LLAMA_X='1'))
        error, _, a = ask('head', old)
        check('a llama.cpp without the patch drafts one token at a time and gets no list', not error and value(a, '--mtp-draft') == '4' and '--mtp-chain' not in a and '--mtp-vocab-file' not in a)
        error, _, a = ask('fast', old)
        words = np.fromfile(value(a, '--mtp-vocab-file'), '<i4').tolist() if a and value(a, '--mtp-vocab-file') else []
        check('a patched one makes all drafts in one graph', not error and value(a, '--mtp-chain') == '1')
        check('and gets the first tokens of the vocabulary, here all 257', not error and words == list(range(257)))
        cli.COMMON = 100
        (old / 'draft.i32').unlink()
        error, _, a = ask('fast', old)
        words = np.fromfile(old / 'draft.i32', '<i4').tolist()
        check('and the tokens of the text, each one once and in order', not error and words == sorted(set(range(100)) | set(text_tokens().tolist())))
        error, _, a = ask('fast', old, '--draft', '0')
        check('without drafting there is no list and no graph for drafts', not error and not any(x.startswith('--mtp') for x in a))
        fast('bad', environment=dict(LLAMA_X=1))
        error, _, a = ask('bad', old)
        check('a switch that is not in quotes is refused', a is None and '"environment"' in (error or ''))
        fast('other', manifest='fast/manifest.json')
        error, _, a = ask('other', old)
        check('a session of other libraries is refused, and the message names --other-libraries', a is None and '--other-libraries' in (error or ''))
        error, _, a = ask('other', old, '--other-libraries')
        check('--other-libraries opens it', not error and value(a, '--session-other-dll') == '1')
        check('and the same libraries need no word about it', '--session-other-dll' not in (ask('fast', old, '--other-libraries')[2] or ['--session-other-dll']))

        # page slots
        error, _, a = ask('head', old, '--pool-pages', '512')
        check('--pool-pages 512: opened as it was saved', not error and sizes(a) == ('512', '40960', '128', None, '4'))
        error, _, a = ask('head', old, '--pool-pages', '301')
        check('--pool-pages 301: the cells follow, in steps of 256', not error and sizes(a) == ('301', '27648', '128', '1', '4'))
        error, printed, a = ask('head', old, '--pool-pages', '63')
        check('the smallest number of slots holds one place', not error and value(a, '--pool-pages') == '63' and asked == ['4-6'] and json.loads(printed)['places'] == 1)
        for n in ('62', '513'):
            error, _, a = ask('head', old, '--pool-pages', n)
            check('--pool-pages %s is refused' % n, a is None and 'from 63 to 512' in (error or ''))
        small = t / 'small'
        write_session(small, dict(pool_pages=40, window_pages=8, scaffold_pages=8, ctx=8192, batch=128, chunk=1024))
        error, _, a = ask('head', small)
        check('a session with fewer than 208 slots is opened as it was saved', not error and sizes(a) == ('40', '8192', '128', None, '4'))

        # distance compression: the limits that were measured, and none within the trained length
        check('the distance compression has the limits of the measurements', [value(cli.squeeze_arguments(n), '--pos-squeeze-max') for n in (524288, 1048576)] == ['532480', '1064960'] and cli.squeeze_arguments(262144) == [])

        # read: the large pool, and one place for the batch
        (t / 'text.txt').write_text('text', 'utf-8')
        fresh = t / 'fresh'
        error, _, a = run('--config', configs['no_head'], 'read', t / 'text.txt', fresh)
        check('read keeps 512 slots, 40,960 cells and batch 128, without drafting', not error and sizes(a) == ('512', '40960', '128', None, None))
        cli.GEOMETRY['batch'] = 512
        faster = t / 'faster'
        error, _, a = run('--config', configs['head'], 'read', t / 'text.txt', faster)
        check('another batch in GEOMETRY: read uses it', not error and sizes(a) == ('512', '40960', '512', None, None))
        for folder in (fresh, faster):
            (folder / 'session').mkdir(exist_ok=True)                       # what the engine would have written
            text_tokens().tofile(folder / 'session' / 'tokens.i32')
            (folder / 'session' / 'session.json').write_text(json.dumps(dict(dll_manifest_sha256=hashlib.sha256(b'').hexdigest())), 'ascii')
        check('ask then uses it for this session', sizes(ask('head', faster)[2] or []) == ('208', '21504', '512', '1', '4'))
        check('and the old batch for the older ones', sizes(ask('head', fresh)[2] or [])[2] == '128' and sizes(ask('head', old)[2] or [])[2] == '128')

        # folders with more libraries: full paths, and a message for one that is not there
        good, wrong = t / 'more.json', t / 'wrong.json'
        kept = json.loads(Path(configs['no_head']).read_text('utf-8-sig'))
        good.write_text(json.dumps(kept | dict(extra_path=['old'])), 'utf-8')
        wrong.write_text(json.dumps(kept | dict(extra_path=['old', '~/nowhere'])), 'utf-8')
        check('extra_path counts from the folder of the file', cli.load_config(str(good))['extra_path'] == [str((t / 'old').resolve())])
        error, _, a = run('--config', wrong, 'read', t / 'text.txt', t / 'never')
        check('a folder of extra_path that does not exist stops the program', a is None and 'extra_path' in (error or '') and 'nowhere' in error)

        # both programs that load llama.cpp find its libraries and get the switches
        seen = {}
        real, E.subprocess = E.subprocess, SimpleNamespace(DEVNULL=None, run=lambda command, **more: seen.update(more, command=command) or SimpleNamespace(returncode=0, stdout=b'[1, 2]', stderr=b''))
        try:
            ids = E.tokenize_file(dict(library_dir=str(t), extra_path=['x/rocm/bin'], environment=dict(LLAMA_X='1'), model='head.gguf'), t / 'text.txt')
        finally:
            E.subprocess = real
        env = seen.get('env') or {}
        check('the tokenizer gets the folders of the libraries first where the system looks for them, and the switches', ids == [1, 2] and env.get('LLAMA_X') == '1'
              and env.get('PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH', '').split(os.pathsep)[:2] == [str(t), 'x/rocm/bin'])
        check('a text with written-out escape sequences or control tokens is read as it is', {'--no-escape', '--no-parse-special'} <= set(seen.get('command', [])))
    print('FAILED: %d' % len(failed) if failed else 'all passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
