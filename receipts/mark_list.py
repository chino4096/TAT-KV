"""Scores answers that may have several parts. One part: mark.right. Several parts: right only if every part is there and nothing else, in any order.

If `in_order` is set (a value before and after a change), the order counts too. An answer that offers a choice ("A or B") is wrong.
"""
from __future__ import annotations

import itertools
import re
import unicodedata

import mark

HARD = re.compile(r'[、,/;\s]+|および|及び|ならびに|並びに')          # always separates two parts
SOFT = re.compile(r'と|や|・')                                        # can also be inside a name: tried only until the number of parts fits
ARROW = re.compile(r'から|→|⇒|->')                                    # separates the values of a change ("from 10 to 20 yen")
EITHER = re.compile(r'または|又は|あるいは|或いは|もしくは|若しくは|それとも|どちらか|いずれか|(?<![A-Za-z])or(?![A-Za-z])', re.I)


def pieces(line: str, n: int, soft: re.Pattern = SOFT):
    """All ways to split the line into exactly n parts."""
    line = unicodedata.normalize('NFKC', line)
    line = re.sub(r'(?<=[0-9]),(?=[0-9]{3}(?![0-9]))', '', line).strip().rstrip('。.')
    parts = [x for x in HARD.split(line) if x]
    missing = n - len(parts)
    places = [(i, m.start(), m.end()) for i, x in enumerate(parts) for m in soft.finditer(x) if 0 < m.start() and m.end() < len(x)]
    if missing < 0 or len(places) > 24:
        return
    for chosen in itertools.combinations(places, missing):
        out = []
        for i, x in enumerate(parts):
            start = 0
            for _, a, b in (c for c in chosen if c[0] == i):
                out.append(x[start:a])
                start = b
            out.append(x[start:])
        if all(out):
            yield out


def right(text: str, expected: list, in_order: bool = False) -> bool:
    line = mark.first_line(text or '')
    if len(expected) == 1:
        return bool(mark.right(line, expected[0]))
    if EITHER.search(unicodedata.normalize('NFKC', line)):
        return False
    return any(all(mark.right(part, key) for part, key in zip(order, expected))
               for parts in pieces(line, len(expected), ARROW if in_order else SOFT)
               for order in ([parts] if in_order else itertools.permutations(parts)))
