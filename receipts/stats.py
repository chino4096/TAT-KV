"""Loading, formatting and statistics for verify.py. Standard library only."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 2 ** 30
TOKEN_BYTES = 73728 // 64 * 16          # keys and values of one token: 16 attention layers
# builds of llama.cpp (see README.md, Evaluation): SHA-256 of the list of their files
OWN_BUILD = '5cb894172f5215e2e40776adff09b3e482959625033c06db7a038914930716e1'
PATCHED_BUILD = '499c990ac47c9f2daf54be582064ace9dc8a1aecf28c220638b17cd76d546a76'          # in the speed tests


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text('utf-8'))


def share(right: int, n: int) -> str:
    return '%.0f%% (%d/%d)' % (100 * right / n, right, n)


def interval(right: int, n: int) -> str:
    """Wilson interval, 95 %."""
    z, p = 1.959964, right / n
    middle, half = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return '%.0f–%.0f%%' % (100 * (middle - half) / (1 + z * z / n), 100 * (middle + half) / (1 + z * z / n))


def clock(seconds: float) -> str:
    return '%d:%02d' % divmod(round(seconds), 60)


def row(name: str, cells) -> str:
    return '| %s | %s |' % (name, ' | '.join(cells))


def sign_test(more: list, less: list) -> tuple:
    """Exact one-sided sign test over the questions that only one of the two prompts got right."""
    a = sum(x['right'] and not y['right'] for x, y in zip(more, less))
    b = sum(y['right'] and not x['right'] for x, y in zip(more, less))
    return a, b, sum(math.comb(a + b, k) for k in range(a, a + b + 1)) / 2 ** (a + b)


def two_sided(first: list, second: list) -> tuple:
    """Exact two-sided sign test; the number that only the first or only the second got right, and p."""
    a = sum(x['right'] and not y['right'] for x, y in zip(first, second))
    b = sum(y['right'] and not x['right'] for x, y in zip(first, second))
    return a, b, min(1.0, 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))


def paired_interval(a: int, b: int, n: int, z: float = 1.959964) -> tuple:
    """Score interval (Tango 1998), 95 %, for the difference of two paired shares; a, b: right in only one of them."""
    def score(d: float) -> float:
        p, q = (2 * n - a + b) * d - a - b, -b * d * (1 - d)
        s = (math.sqrt(max(0.0, p * p - 8 * n * q)) - p) / (4 * n)
        v = n * (2 * s + d * (1 - d))
        return (a - b - n * d) / math.sqrt(v) if v > 0 else math.copysign(math.inf, a - b - n * d)
    ends = []
    for side in (-1, 1):
        inner, outer = (a - b) / n, float(side)
        for _ in range(80):
            middle = (inner + outer) / 2
            inner, outer = (middle, outer) if abs(score(middle)) < z else (inner, middle)
        ends.append(outer)
    return tuple(ends)


def holm(p: list) -> list:
    """Correction for testing several comparisons."""
    out, top = [0.0] * len(p), 0.0
    for i, k in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        out[k] = top = max(top, min(1.0, (len(p) - i) * p[k]))
    return out


def sign_flips(differences: list) -> float:
    """Exact two-sided permutation test for paired differences (integers): the share of all sign changes whose sum is at least as large."""
    ways = {0: 1}
    for d in differences:
        more = {}
        for s, n in ways.items():
            for x in (s + d, s - d):
                more[x] = more.get(x, 0) + n
        ways = more
    seen = abs(sum(differences))
    return sum(n for s, n in ways.items() if abs(s) >= seen) / 2 ** len(differences)
