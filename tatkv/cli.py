"""Two commands: `read` prefills a text once and saves the session, `ask` reopens it and answers questions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import text as T
from .engine import Engine, EngineError, free_ram_gib, tokenize_file

ROOT = Path(__file__).resolve().parent.parent
MAX_TOKENS = 1048576            # the longest text that was measured
NATIVE = 262144                 # the model was trained up to here; longer texts need the position squeeze
QUESTION_ROOM = 8192            # tokens kept free for a question and its answer
# The sizes of a session, as measured. `ask` takes them from the saved session, so a change here counts for the next `read`.
# A settings file may change them with "geometry" (made for small tests).
GEOMETRY = dict(pool_pages=512, window_pages=T.WINDOW, scaffold_pages=58, ctx=40960, batch=128, chunk=2048)
# `ask` opens the session with fewer page slots: the fewer cells are in use, the faster a token is computed.
ASK_POOL = 208                  # the scaffold (58), the first pages (2) and 64 places of 3 pages; neighbours overlap, and the measured questions needed at most 205
ASK_ROOM = 4096                 # cells for one question and its answer
DRAFT = 4                       # tokens drafted ahead in one round, by the NextN (MTP) head of the model or copied from the prompt
LOOKUP = 3                      # copy the draft from the prompt or the answer so far when at least this many tokens repeat
ACCEPT = 0.2                    # keep a drafted token when its probability is at least this part of the best token's (never for tokens with digits)
COMMON = 16384                  # the drafting head may always choose from this many first tokens of the vocabulary (the most common ones), and from those of the text
LLAMA = 'llama.dll' if os.name == 'nt' else 'libllama.so'
AS_TEXT = 8                     # the best places are also put before the question as text, not only as cached KV
COPIES = 2                      # that text and the question stand in the prompt twice: more answers are right, and the first token comes later
PAGE_BYTES = 16 * 73728         # keys and values of one page, 16 layers

# The chat form of the model (Qwen style), with an empty thinking part. A plain "Question: ... Answer:" ends at once without a word.
HEAD = '<|im_start|>user\n'
QUESTION = '\n\n{instruction}\n{question}'                                      # after the passages
END = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
CHAT = '\n\n' + HEAD + QUESTION[2:] + END                                       # without passages

SAY = {
    'ja': dict(
        prompt='上の文章を読んで、次の問いに答えてください。答えだけを、文章の言葉で短く書いてください。', ask='問> ', where='答えと一致する所', about='関係のありそうな所(答えと一致する字は見つからない)',
        reading='読んでいます', written='SSD に書いた量', read='読み終わりました', opening='開いています', closing='終わります'),
    'en': dict(
        prompt='Read the text above and answer the following question. Write only the answer, briefly, in the words of the text.', ask='question> ', where='matches a retrieved passage at', about='no match for the answer; related passage at',
        reading='reading', written='written to the SSD', read='done', opening='opening', closing='closing'),
}


def fail(message: str) -> None:
    raise SystemExit('tatkv: ' + message)


def load_config(path: Optional[str]) -> dict:
    """The settings. Relative paths in the file count from the folder of the file."""
    file = Path(path).resolve() if path else ROOT / 'config.json'
    if not file.is_file():
        fail('no settings file: %s (copy config.example.json and fill in the paths)' % file)
    c = json.loads(file.read_text('utf-8-sig'))
    for key in ('engine', 'model', 'library_dir', 'manifest'):
        if key not in c:
            fail('"%s" is missing in %s' % (key, file))
        c[key] = str((file.parent / c[key]).resolve())       # the engine runs in another folder: only full paths work there
        if not Path(c[key]).exists():
            fail('"%s" in %s does not exist: %s' % (key, file, c[key]))
    c['extra_path'] = [str((file.parent / x).resolve()) for x in c.get('extra_path', [])]
    for x in c['extra_path']:
        if not Path(x).is_dir():
            fail('a folder of "extra_path" in %s does not exist: %s' % (file, x))
    c.setdefault('device', 'ROCm0')
    c.setdefault('gpu_layers', 99)
    c.setdefault('language', 'ja')
    environment = c.setdefault('environment', {})
    if not isinstance(environment, dict) or not all(isinstance(v, str) for v in environment.values()):
        fail('"environment" in %s must be names and values, both in quotes' % file)
    return c


def squeeze_arguments(prefix: int) -> List[str]:
    """Texts beyond the trained length: far pages are moved closer so that no distance exceeds what the model knows."""
    if prefix <= NATIVE:
        return []
    far = math.ceil((prefix + max(QUESTION_ROOM, prefix // 64)) / 1024) * 1024          # as measured: 532,480 for 524,288 tokens, 1,064,960 for 1,048,576
    return ['--pos-squeeze-max', str(far), '--pos-squeeze-t1', '65536', '--pos-squeeze-t2', '131072']


def ask_geometry(saved: Dict[str, int], pool: Optional[int]) -> Dict[str, int]:
    """The sizes for `ask`: those of the saved session, with fewer page slots and only the cells that these need."""
    if pool is None:
        pool = min(ASK_POOL, saved['pool_pages'])
    least = saved['scaffold_pages'] + T.SINK + 3
    if not least <= pool <= saved['pool_pages']:
        fail('--pool-pages must be from %d to %d for this session' % (least, saved['pool_pages']))
    if pool == saved['pool_pages']:
        return dict(saved)
    cells = (pool + saved['window_pages']) * T.PAGE + ASK_ROOM
    return dict(saved, pool_pages=pool, ctx=-(-cells // 256) * 256)       # llama.cpp counts cells in steps of 256


def check_drafting(tokens: int, model: str) -> None:
    """Stops before the engine is started when the model file cannot draft. Nothing is switched off silently."""
    if not 0 <= tokens <= 8:
        fail('--draft must be from 0 to 8')
    if tokens:
        layers = T.read_gguf_nextn_layers(model)
        if layers != 1:
            fail('drafting needs a model file with one NextN (MTP) layer, this one has %d: %s\nUse --draft 0 to ask without drafting.' % (layers, model))


def is_patched(config: dict) -> bool:
    """Is this the llama.cpp with the patch of this repository? Only that one can draft from a list of tokens and make all drafts in one graph: the release stops with an assertion there."""
    return b'llama_mtp_set_draft_vocab' in Path(config['library_dir'], LLAMA).read_bytes()


def check_libraries(session: Path, manifest: str, allowed: bool) -> List[str]:
    """A session belongs to the libraries that it was saved with. Others compute slightly different numbers, so opening it with them has to be asked for."""
    saved = json.loads((session / 'session.json').read_text('utf-8'))['dll_manifest_sha256'].lower()
    if saved == hashlib.sha256(Path(manifest).read_bytes()).hexdigest():
        return []
    if not allowed:
        fail('this text was saved with other llama.cpp libraries than the ones in the settings file.\nOpen it anyway with --other-libraries, or read the text again.')
    return ['--session-other-dll', '1']


def common_arguments(tokens: Path, scaffold: Path, prefix: int, g: Dict[str, int], out: Path) -> List[str]:
    return ['--tokens', str(tokens), '--prefix', str(prefix), '--ctx', str(g['ctx']), '--batch', str(g['batch']), '--chunk', str(g['chunk']),
            '--window-pages', str(g['window_pages']), '--fetch', 'pool', '--pool-pages', str(g['pool_pages']), '--pool-insert-recent', '1', '--search', 'none',
            '--freeze-window', '1', '--audit', 'light', '--copy-batch', '1', '--scaffold-file', str(scaffold), '--out', str(out)]


class Book:
    """A saved text: `book.json`, the scaffold list, and the engine's own files in `session`."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        file = folder / 'book.json'
        if not file.is_file():
            fail('no saved text in %s (make one with: python -m tatkv read <text file> <folder>)' % folder)
        self.info = json.loads(file.read_text('utf-8'))
        self.prefix = int(self.info['tokens'])
        self.geometry = self.info['geometry']
        self.session = folder / 'session'
        self.scaffold = folder / 'scaffold.tsv'

    def load_text(self, config: dict) -> None:
        tokens = np.fromfile(self.session / 'tokens.i32', '<i4')
        if len(tokens) != self.prefix:
            fail('tokens.i32 does not belong to this text')
        self.tokens = tokens
        self.vocabulary = T.read_gguf_vocabulary(config['model'])
        self.pages = T.page_texts(tokens.tolist(), self.vocabulary)
        self.blank = [self.vocabulary.index(b'\n\n')] if b'\n\n' in self.vocabulary else [self.vocabulary.index(b'\n')] * 2      # an empty line
        self.search = T.WordSearch(self.pages, self.geometry['window_pages'])

    def draft_list(self, config: dict) -> Path:
        """A file with the tokens that the drafting head may choose from: a short list makes a draft cheaper. A token outside of it is never drafted, but the model itself can still write it."""
        file = self.folder / 'draft.i32'
        if not file.exists():
            vocabulary = T.read_gguf_vocabulary(config['model'])
            ends = [vocabulary.index(x) for x in (b'<|endoftext|>', b'<|im_start|>', b'<|im_end|>') if x in vocabulary]
            text = np.fromfile(self.session / 'tokens.i32', '<i4')
            np.unique(np.concatenate([text, np.arange(min(COMMON, len(vocabulary))), np.array(ends, int)])).astype('<i4').tofile(file)
        return file

    def last_page(self) -> int:
        return self.prefix // T.PAGE - self.geometry['window_pages'] - 1

    def find(self, question: str, count: int, as_text: int = 0) -> Tuple[List[Set[int]], List[Set[int]]]:
        """(pages whose KV is fetched, pages that are read again as text), both as windows, best first.
        The KV windows are as many as fit into the GPU pool; the last pages are on the GPU anyway. The text windows come from the whole text."""
        room = self.geometry['pool_pages'] - self.geometry['scaffold_pages'] - T.SINK      # the last pages have cells of their own
        found: List[Set[int]] = []
        loaded: Set[int] = set()
        for p in self.search.rank(question, count):
            window = {q for q in (p - 1, p, p + 1) if T.SINK <= q <= self.last_page()}
            if len(loaded | window) > room:
                break
            loaded |= window
            found.append(window)
        last = self.prefix // T.PAGE - 1
        return found, [{q for q in (p - 1, p, p + 1) if T.SINK <= q <= last} for p in (self.search.rank(question, as_text, 0) if as_text else [])]

    def passages(self, pages: Set[int]) -> List[int]:
        """The tokens of these pages in the order of the text. Neighbours are joined, others are separated by an empty line; cut characters at the edges are dropped."""
        text = lambda ids: b''.join(self.vocabulary[i] for i in ids).decode('utf-8', 'replace')
        out: List[int] = []
        run: List[int] = []
        for p in [*sorted(pages), None]:
            if run and (p is None or p != run[-1] + 1):
                ids = self.tokens[run[0] * T.PAGE:(run[-1] + 1) * T.PAGE].tolist()
                while text(ids[:4]).startswith('\ufffd'):
                    ids = ids[1:]
                while text(ids[-4:]).endswith('\ufffd'):
                    ids = ids[:-1]
                out += (self.blank if out else []) + ids
                run = []
            if p is not None:
                run.append(p)
        return out

    def evidence(self, answer: str, found: Sequence[Set[int]]) -> Tuple[bool, float, str]:
        """(a match was found, position in the text 0..1, excerpt). Compares letters and digits after normalisation."""
        bare = lambda s: ''.join(c for c in T.normalize(s) if c.isalnum())
        a = bare(answer)
        for pages in found:
            order = sorted(pages)
            for p in order:                      # the narrowest pair of pages that holds the answer
                pair = ''.join(self.pages[q] for q in (p, p + 1) if q in pages)
                if len(a) > 1 and a in bare(pair):
                    k = pair.find(answer.strip())
                    start = max(0, (k if k >= 0 else len(pair) // 3) - 60)
                    return True, p / len(self.pages), ' '.join(pair[start:start + 160].split())
        pages = sorted(found[0])
        middle = pages[len(pages) // 2]
        return False, middle / len(self.pages), ' '.join(self.pages[middle].split())[:160]


# ---------------------------------------------------------------- read
def command_read(args: argparse.Namespace, config: dict) -> int:
    language = args.language or config['language']
    say = SAY[language]
    source, folder = Path(args.text).resolve(), Path(args.folder).resolve()
    g = {**GEOMETRY, **config.get('geometry', {})}
    if not source.is_file():
        fail('no such file: %s' % source)
    if folder.exists():
        fail('the folder exists already: %s (delete it, or choose another name)' % folder)
    ids = tokenize_file(config, source)
    vocabulary = T.read_gguf_vocabulary(config['model'])
    newline = vocabulary.index(b'\n')
    prefix = -(-len(ids) // T.PAGE) * T.PAGE
    if prefix > MAX_TOKENS:
        fail('the text has %d tokens; the limit is %d' % (len(ids), MAX_TOKENS))
    try:
        fixed = T.scaffold(prefix // T.PAGE, g['scaffold_pages'], g['window_pages'])
    except ValueError as e:
        fail(str(e))
    if prefix // T.PAGE - g['window_pages'] <= g['pool_pages']:
        fail('the text has only %d tokens; an ordinary chat program holds it on the GPU as a whole' % len(ids))
    size = prefix // T.PAGE * PAGE_BYTES
    folder.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder.parent).free
    if free < size + 10 * 2 ** 30:
        fail('needs %.1f GiB of free disk space (10 GiB of it stay free), found %.1f' % (size / 2 ** 30 + 10, free / 2 ** 30))
    ram = max(1, min(int(free_ram_gib() - 13), -(-size // 2 ** 30)))
    folder.mkdir()
    tokens = folder / 'read.i32'
    np.array(ids + [newline] * (prefix - len(ids)), '<i4').tofile(tokens)
    (folder / 'scaffold.tsv').write_text('# schema: X7-PAGE-SCHEDULE-v2\nalways\t0-%d,%s\n' % (T.SINK - 1, T.page_ranges(fixed)), 'ascii', newline='\n')
    print('%s: %d tokens, %.1f GiB on disk' % (source.name, len(ids), size / 2 ** 30), flush=True)
    session = folder / 'session'
    arguments = common_arguments(tokens, folder / 'scaffold.tsv', prefix, g, folder / 'read-log') + [
        '--session-save', str(session), '--session-min-free-gib', '8', '--shelf-ssd-path', str(session / 'pages.bin'),
        '--shelf-keep', '1', '--shelf-ram-limit-gib', str(ram), '--shelf-max-write-gib', '%d' % (size // 2 ** 30 + 2)]
    start = time.time()
    done = threading.Event()
    with Engine(config, arguments, folder / 'read.err', stdin=False) as engine:
        def progress() -> None:
            while not done.wait(5):
                # The engine keeps the first pages in RAM, so nothing is written for a while: show the time, not a percentage.
                print('\r%s: %d s, %s %.1f / %.1f GiB ' % (say['reading'], time.time() - start, say['written'], min(size, engine.written_bytes()) / 2 ** 30, size / 2 ** 30), end='', flush=True)

        watcher = threading.Thread(target=progress, daemon=True)
        watcher.start()
        for _ in engine.lines():
            pass
        code = engine.process.wait()
        done.set()
        watcher.join()
        print()
        if code:
            fail(engine.failure())
    info = dict(title=source.stem, source=source.name, tokens=prefix, text_tokens=len(ids), created=time.strftime('%Y-%m-%d %H:%M:%S'),
                language=language, geometry=g, version='0.2.2')
    (folder / 'book.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), 'utf-8')
    tokens.unlink()
    print('%s: %.0f s' % (say['read'], time.time() - start))
    return 0


# ---------------------------------------------------------------- ask
def answer(engine: Engine, book: Book, config: dict, say: Dict, name: str, question: str, args: argparse.Namespace) -> dict:
    start = time.time()
    found, again = book.find(question, args.places, args.as_text)
    pages = T.page_ranges(set().union(*found))
    show = (lambda s: None) if args.json else (lambda s: print(s, end='', flush=True))
    fill = dict(instruction=say['prompt'], question=question.replace('<|', '< |'))      # a question cannot end the user's turn
    if again:
        body = book.passages(set().union(*again)) + engine.tokenize(QUESTION.format(**fill))
        prompt = book.blank + engine.tokenize(HEAD) + body + (book.blank + body) * (args.text_copies - 1) + engine.tokenize(END)
        if len(prompt) + args.max_new > ASK_ROOM:
            raise EngineError('the text of %d windows%s and %d new tokens do not fit into %d tokens: use a smaller --as-text or --max-new%s' % (len(again), *((' (given twice)', args.max_new, ASK_ROOM, ', or --text-copies 1') if args.text_copies > 1 else ('', args.max_new, ASK_ROOM, ''))))
    else:
        prompt = engine.tokenize(CHAT.format(**fill))
    r = engine.ask(name, prompt, pages, args.max_new, show, squeeze=book.prefix > NATIVE)
    said = r['gen_text'].strip()
    here, position, excerpt = book.evidence(said, again + found)
    return dict(question=question, answer=said, seconds=round(time.time() - start, 2), match_found=here, position=round(position, 4),
                excerpt=excerpt, places=len(found), finished=r['stop_reason'] != 'max_new')


def command_ask(args: argparse.Namespace, config: dict) -> int:
    book = Book(Path(args.folder).resolve())
    saved_pool = book.geometry['pool_pages']
    if not 0 <= args.accept <= 1:
        fail('--accept must be from 0 to 1')
    if args.as_text < 0 or args.places < 1:
        fail('--as-text must be 0 or more, and --places 1 or more')
    if args.text_copies not in (1, 2):
        fail('--text-copies must be 1 or 2')
    book.geometry = ask_geometry(book.geometry, args.pool_pages)
    check_drafting(args.draft, config['model'])
    other = check_libraries(book.session, config['manifest'], args.other_libraries)
    say = SAY[args.language or book.info.get('language') or config['language']]
    log = book.folder / 'ask-log' / time.strftime('%Y%m%d-%H%M%S')
    log.parent.mkdir(exist_ok=True)
    stops = log.with_suffix('.stops.json')
    stops.write_text(json.dumps({'schema': 'X13-STOPS-v1', 'strings': ['\n']}), 'ascii')
    arguments = common_arguments(book.session / 'tokens.i32', book.scaffold, book.prefix, book.geometry, log) + [
        '--session-load', str(book.session), '--shelf-ram-limit-gib', str(config.get('ram_gib', 2)), '--ask-stdin', '1', '--ask-max-cells', str(ASK_ROOM),
        '--ask-stops', str(stops), '--ask-limit-s', '600', '--ask-batch-nosearch', '1'] + squeeze_arguments(book.prefix) + other
    if book.geometry['pool_pages'] < saved_pool:
        arguments += ['--session-shrink-pool', '1']
    if args.draft:
        arguments += ['--mtp-draft', str(args.draft), '--mtp-lookup-min', str(LOOKUP)]
        if is_patched(config):
            arguments += ['--mtp-chain', '1', '--mtp-vocab-file', str(book.draft_list(config))]
        if args.accept:
            arguments += ['--mtp-accept-ratio', str(args.accept)]
    start = time.time()
    if not args.json:
        print('%s: %s (%d tokens)' % (say['opening'], book.info['title'], book.info['text_tokens']), flush=True)
    with Engine(config, arguments, log.with_suffix('.err'), stdin=True) as engine:
        book.load_text(config)
        engine.wait_ready()
        if not args.json:
            print('%.0f s\n' % (time.time() - start), flush=True)
        number = 0
        while True:
            if args.question:
                if number == len(args.question):
                    break
                question = args.question[number]
            else:
                try:
                    question = input(say['ask']).strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not question:
                    continue
                if question in ('quit', 'exit'):
                    break
            number += 1
            try:
                r = answer(engine, book, config, say, 'q%05d' % number, question, args)
            except EngineError as e:
                if engine.process.poll() is not None:
                    fail(str(e))
                print('! %s' % e, file=sys.stderr)
                continue
            if args.json:
                print(json.dumps(r, ensure_ascii=False), flush=True)
            else:
                print('\n   %s %.1f%%: %s\n   (%.1f s)\n' % (say['where'] if r['match_found'] else say['about'], 100 * r['position'], r['excerpt'], r['seconds']), flush=True)
        if not args.json:
            print(say['closing'], flush=True)
    return engine.process.returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(prog='tatkv', description='Paged KV cache for very long contexts on a 16 GB GPU: prefill once, keep the KV on the SSD, fetch the pages a query needs.')
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('read', help='prefill a UTF-8 text file and save the session')
    r.add_argument('text')
    r.add_argument('folder')
    a = sub.add_parser('ask', help='ask questions about a saved session')
    a.add_argument('folder')
    a.add_argument('-q', '--question', action='append', help='ask this and end (can be given more than once)')
    a.add_argument('--json', action='store_true', help='one JSON object per answer')
    a.add_argument('--places', type=int, default=64, help='how many windows of the text (3 pages each) are fetched as cached KV, best first (default %(default)s; many more need a larger --pool-pages)')
    a.add_argument('--max-new', type=int, default=64, help='longest answer in tokens')
    a.add_argument('--as-text', type=int, default=AS_TEXT, metavar='N', help='how many of the best windows are also read again as text before the question (default %(default)s, 0 = cached KV only: the first token comes sooner)')
    a.add_argument('--text-copies', type=int, default=COPIES, metavar='1|2', help='how often this text and the question are put into the prompt: 2 (default) gives more right answers, 1 an earlier first token; always 1 with --as-text 0')
    a.add_argument('--draft', type=int, default=DRAFT, metavar='N', help='tokens drafted ahead in one round, copied from the prompt or made by the NextN (MTP) head of the model (default %(default)s, 0 = no drafting)')
    a.add_argument('--accept', type=float, default=ACCEPT, metavar='R', help='also keep a drafted token when its probability is at least R times that of the best token (default %(default)s; larger is stricter; 0 = only the best token, as without drafting)')
    a.add_argument('--pool-pages', type=int, metavar='N', help='page slots on the GPU while asking (default: %d, or all slots of a session that has fewer)' % ASK_POOL)
    a.add_argument('--other-libraries', action='store_true', help='open a text that was saved with other llama.cpp libraries than the ones in the settings file')
    for x in (p, r, a):                          # these two may stand before or after the command
        rest = {} if x is p else dict(default=argparse.SUPPRESS)
        x.add_argument('--config', help='settings file (default: config.json next to the tatkv folder)', **rest)
        x.add_argument('--language', choices=sorted(SAY), help='language of the prompt and the messages (ask: default as in read)', **rest)
    args = p.parse_args(argv)
    config = load_config(args.config)
    try:
        return dict(read=command_read, ask=command_ask)[args.command](args, config)
    except EngineError as e:
        fail(str(e))
        return 1
