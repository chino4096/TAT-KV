"""Finds the parts of a saved text that belong to a question.

The text is cut into pages of 64 tokens. A window is a page with its two neighbours.
Windows are ranked by BM25 over pairs and triples of characters, so no word splitter is needed.
"""
from __future__ import annotations

import codecs
import collections
import math
import re
import struct
from typing import Iterable, List, Optional, Sequence

PAGE = 64       # tokens per page
SINK = 2        # the first pages always stay on the GPU
WINDOW = 64     # the last pages always stay on the GPU

# ---------------------------------------------------------------- numbers and years are written in many ways
_DIGIT = {c: i for i, c in enumerate('〇一二三四五六七八九')}
_DIGIT['○'] = 0
_UNIT = {'十': 10, '百': 100, '千': 1000}
_BIG = {'万': 10 ** 4, '億': 10 ** 8, '兆': 10 ** 12}
_WIDE = str.maketrans('０１２３４５６７８９．％', '0123456789.%')
_ERAS = (('令和', 2018), ('平成', 1988), ('昭和', 1925))
_SKIP = set('、。「」()・?？,.○')


def _kanji_number(match: 're.Match[str]') -> str:
    s = match.group(0)
    if not any(c in _UNIT or c in _BIG for c in s):
        return ''.join(str(_DIGIT[c]) for c in s)
    total = section = current = 0
    for c in s:
        if c in _DIGIT:
            current = current * 10 + _DIGIT[c]
        elif c in _UNIT:
            section += (current or 1) * _UNIT[c]
            current = 0
        else:
            total += ((section + current) or 1) * _BIG[c]
            section = current = 0
    return str(total + section + current)


def normalize(s: str) -> str:
    """Same number, same letters: 三十五 -> 35, 令和八年 -> 2026年, ％ -> %."""
    s = s.translate(_WIDE)
    s = re.sub('[〇○一二三四五六七八九十百千万億兆]+', _kanji_number, s)
    s = re.sub(r'(\d+)[・.](\d+)', r'\1.\2', s)
    for era, base in _ERAS:
        s = re.sub(era + r'(\d+)年', lambda m, b=base: '%d年' % (b + int(m.group(1))), s)
    return s.replace('パーセント', '%')


def grams(s: str) -> List[str]:
    s = ''.join(c for c in normalize(s) if not c.isspace() and c not in _SKIP)
    return [s[i:i + n] for n in (2, 3) for i in range(len(s) - n + 1)]


# ---------------------------------------------------------------- tokens -> text of every page
def _bytes_of_gpt2_char() -> dict:
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table = {chr(b): b for b in keep}
    extra = 0
    for b in range(256):
        if b not in keep:
            table[chr(256 + extra)] = b
            extra += 1
    return table


def read_gguf_vocabulary(path: str) -> List[bytes]:
    """The bytes of every token, read from the header of a GGUF model file (GPT-2 style vocabularies)."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, 'rb') as f:
        def u32() -> int:
            return struct.unpack('<I', f.read(4))[0]

        def u64() -> int:
            return struct.unpack('<Q', f.read(8))[0]

        def string() -> bytes:
            return f.read(u64())

        if f.read(4) != b'GGUF' or u32() not in (2, 3):
            raise ValueError('not a GGUF v2/v3 file: ' + path)
        u64()                                    # number of tensors
        tokens: List[bytes] = []
        model = b''
        kinds: List[int] = []
        for _ in range(u64()):
            key = string()
            kind = u32()
            if kind == 8:
                value = string()
                if key == b'tokenizer.ggml.model':
                    model = value
            elif kind == 9:
                item, count = u32(), u64()
                if item == 8:
                    if key == b'tokenizer.ggml.tokens':
                        tokens = [string() for _ in range(count)]
                    else:
                        for _ in range(count):
                            f.seek(u64(), 1)
                elif key == b'tokenizer.ggml.token_type' and item in (4, 5):
                    kinds = list(struct.unpack('<%di' % count, f.read(4 * count)))
                else:
                    f.seek(sizes[item] * count, 1)
            else:
                f.seek(sizes[kind], 1)
            if tokens and kinds and model:
                break
    if model != b'gpt2' or not tokens or len(kinds) != len(tokens):
        raise ValueError('this program needs a GPT-2 style vocabulary (found %r)' % model)
    back = _bytes_of_gpt2_char()
    out = []
    for raw, kind in zip(tokens, kinds):
        s = raw.decode('utf-8')
        if kind == 1:                            # normal token: every character stands for one byte
            out.append(bytes(back[c] for c in s))
        else:                                    # control, user-defined, unused: written as it is
            out.append(raw)
    return out


def read_gguf_nextn_layers(path: str) -> int:
    """How many NextN (MTP) layers the header of a GGUF model file declares. 0: there is no head to draft with."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, 'rb') as f:
        def number(size: int) -> int:
            return int.from_bytes(f.read(size), 'little')

        if f.read(4) != b'GGUF' or number(4) not in (2, 3):
            raise ValueError('not a GGUF v2/v3 file: ' + path)
        number(8)                                # number of tensors
        for _ in range(number(8)):
            key = f.read(number(8))
            kind = number(4)
            if kind == 8:
                f.seek(number(8), 1)
            elif kind == 9:
                item, count = number(4), number(8)
                if item == 8:
                    for _ in range(count):
                        f.seek(number(8), 1)
                else:
                    f.seek(sizes[item] * count, 1)
            elif key.endswith(b'.nextn_predict_layers'):
                return number(sizes[kind])
            else:
                f.seek(sizes[kind], 1)
    return 0


def page_texts(tokens: Sequence[int], vocabulary: Sequence[bytes]) -> List[str]:
    """The text of every page. A character that is split between two pages belongs to the page where it starts."""
    if len(tokens) % PAGE:
        raise ValueError('the number of tokens must be a multiple of %d' % PAGE)
    pieces = [vocabulary[t] for t in tokens]
    whole = b''.join(pieces).decode('utf-8', 'replace')
    ends, count = [], 0
    for i, piece in enumerate(pieces):
        count += sum(1 for b in piece if b & 0xC0 != 0x80)
        if i % PAGE == PAGE - 1:
            ends.append(count)
    if ends and ends[-1] == len(whole):
        return [whole[a:b] for a, b in zip([0] + ends[:-1], ends)]
    decoder = codecs.getincrementaldecoder('utf-8')('replace')      # broken bytes inside the text
    n = len(pieces) // PAGE
    return [decoder.decode(b''.join(pieces[p * PAGE:(p + 1) * PAGE]), final=p == n - 1) for p in range(n)]


# ---------------------------------------------------------------- ranking
class WordSearch:
    """BM25 over windows of three pages."""

    def __init__(self, pages: Sequence[str], recent: int = WINDOW, k1: float = 1.2, b: float = 0.75) -> None:
        self.n, self.recent = len(pages), recent
        self.k1, self.b = k1, b
        self.postings = collections.defaultdict(list)
        self.length = [0] * self.n
        for p in range(self.n):
            found = collections.Counter(grams(''.join(pages[max(0, p - 1):p + 2])))
            self.length[p] = sum(found.values())
            for g, f in found.items():
                self.postings[g].append((p, f))
        self.mean = sum(self.length) / self.n

    def rank(self, question: str, count: int, recent: Optional[int] = None) -> List[int]:
        """The middle pages of the best windows, best first. The first pages and the `recent` last ones (always on the GPU) are left out; recent=0 searches up to the end."""
        recent = self.recent if recent is None else recent
        score = [0.0] * self.n
        for g in sorted(set(grams(question))):
            hits = self.postings.get(g)
            if not hits:
                continue
            weight = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for p, f in hits:
                score[p] += weight * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.length[p] / self.mean))
        return sorted(range(SINK, self.n - recent), key=lambda p: (-score[p], p))[:count]


def page_ranges(pages: Iterable[int]) -> str:
    """{1, 2, 3, 7} -> '1-3,7' (the way the engine wants its page lists)."""
    out: List[List[int]] = []
    for p in sorted(set(pages)):
        if out and p == out[-1][1] + 1:
            out[-1][1] = p
        else:
            out.append([p, p])
    return ','.join('%d-%d' % (a, b) if a != b else '%d' % a for a, b in out) or '-'


def scaffold(n_pages: int, count: int = 58, recent: int = WINDOW) -> List[int]:
    """Evenly spaced pages that always stay on the GPU. Without them even answers from nearby text break."""
    far = n_pages - SINK - recent
    if far < 2 * count:
        raise ValueError('the text is too short for this program: %d pages' % n_pages)
    return [SINK + ((2 * m + 1) * far) // (2 * count) for m in range(count)]
