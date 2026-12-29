"""Draws the charts of README.md as SVG, straight from the records in receipts/.

    python docs/charts.py        writes docs/vram.svg, docs/prefill-and-accuracy.svg and docs/decode.svg
"""
from __future__ import annotations

import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'receipts'))
import verify  # noqa: E402

BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#c2c2c2'
INK, SECOND, GRID, BASE, PAPER = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#ffffff'
CARD = 15.92                            # GiB, dedicated memory of the Radeon RX 9070 XT
FONT = "system-ui, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


class Drawing:
    def __init__(self, width: int, height: int, label: str) -> None:
        self.size = (width, height)
        self.parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img" aria-label="%s" font-family="%s">' % (
            width, height, width, height, escape(label, True), escape(FONT, True)), '<rect width="100%%" height="100%%" fill="%s"/>' % PAPER]

    def text(self, x: float, y: float, s: str, size: int = 18, fill: str = INK, anchor: str = 'start', weight: int = 400, halo: bool = False) -> None:
        self.parts.append('<text x="%.1f" y="%.1f" font-size="%d" fill="%s" text-anchor="%s" font-weight="%d"%s>%s</text>' % (
            x, y, size, fill, anchor, weight, ' stroke="%s" stroke-width="6" paint-order="stroke"' % PAPER if halo else '', escape(s)))

    def line(self, points, color: str, width: float = 1, dash: str = '') -> None:
        self.parts.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="%g" stroke-linejoin="round" stroke-linecap="%s"%s/>' % (
            ' '.join('%.1f,%.1f' % p for p in points), color, width, 'butt' if dash else 'round', ' stroke-dasharray="%s"' % dash if dash else ''))

    def dot(self, x: float, y: float, color: str, hollow: bool = False) -> None:
        self.parts.append('<circle cx="%.1f" cy="%.1f" r="9" fill="%s"/>' % (x, y, PAPER))
        self.parts.append('<circle cx="%.1f" cy="%.1f" r="6" fill="%s" stroke="%s" stroke-width="2"/>' % (x, y, PAPER if hollow else color, color))

    def column(self, x: float, base: float, top: float, width: float, color: str) -> None:
        r = min(4, (base - top) / 2)
        self.parts.append('<path d="M%.1f %.1fV%.1fQ%.1f %.1f %.1f %.1fH%.1fQ%.1f %.1f %.1f %.1fV%.1fZ" fill="%s"/>' % (
            x, base, top + r, x, top, x + r, top, x + width - r, x + width, top, x + width, top + r, base, color))

    def save(self, name: str) -> None:
        (HERE / name).write_text('\n'.join(self.parts) + '\n</svg>\n', 'utf-8', newline='\n')
        print(name)


def gpu_memory(n: dict) -> None:
    d = Drawing(1200, 640, 'Peak VRAM by context length')
    left, right, top, bottom, highest = 92, 860, 132, 540, 30
    x = lambda tokens: left + (right - left) * tokens / 1048576
    y = lambda gib: bottom - (bottom - top) * gib / highest
    d.text(32, 48, 'Peak VRAM stays flat up to a 1M-token context', 28, weight=600)
    d.text(32, 82, 'Peak process VRAM in GiB, weights included. Ternary-Bonsai-2.5-27B, RX 9070 XT 16 GB, Windows 11, llama.cpp HIP', 18, SECOND)
    for g in range(0, highest + 1, 5):
        d.line([(left, y(g)), (right, y(g))], BASE if g == 0 else GRID)
        d.text(left - 14, y(g) + 6, str(g), 17, SECOND, 'end')
    d.line([(left, y(CARD)), (right, y(CARD))], SECOND, 1.5, '6 4')
    d.text(right + 20, y(CARD) + 6, 'RX 9070 XT: 15.9 GiB', 18, SECOND)
    lengths = verify.LENGTHS
    d.line([(x(lengths[0]), y(n['full'][lengths[0]])), (x(lengths[-1]), y(n['full'][lengths[-1]]))], ORANGE, 2)
    d.line([(x(t), y(n['peak'][t])) for t in lengths], BLUE, 2)
    for t in lengths:
        d.dot(x(t), y(n['full'][t]), ORANGE, hollow=t != lengths[0])
        d.dot(x(t), y(n['peak'][t]), BLUE)
    d.text(right + 20, y(n['full'][lengths[-1]]) - 4, 'Full KV in VRAM', 18, weight=600)
    d.text(right + 20, y(n['full'][lengths[-1]]) + 20, '%.1f GiB (calculated)' % n['full'][lengths[-1]], 18, SECOND)
    d.text(right + 20, y(n['peak'][lengths[-1]]) - 4, 'TAT-KV (paged KV)', 18, weight=600)
    d.text(right + 20, y(n['peak'][lengths[-1]]) + 20, '%.2f GiB (measured)' % n['peak'][lengths[-1]], 18, SECOND)
    for t in lengths:
        d.line([(x(t), bottom), (x(t), bottom + 7)], BASE)
        d.text(x(t), bottom + 30, format(t, ','), 17, SECOND, 'middle')
    d.text((left + right) / 2, bottom + 62, 'Context length (tokens)', 17, SECOND, 'middle')
    d.dot(right + 28, top - 6, SECOND)
    d.text(right + 44, top, 'measured', 17, SECOND)
    d.dot(right + 158, top - 6, SECOND, hollow=True)
    d.text(right + 174, top, 'calculated', 17, SECOND)
    d.save('vram.svg')


def panels(d: Drawing, top: float = 150, bottom: float = 440) -> tuple:
    """Two helpers for charts with columns: one draws the title and the scale of a panel, the other its columns."""
    def panel(left: float, right: float, title: str, note: str, highest: int, step: int, unit: str) -> None:
        d.text(left - 60, 48, title, 24, weight=600)
        d.text(left - 60, 80, note, 17, SECOND)
        for v in range(0, highest + 1, step):
            y = bottom - (bottom - top) * v / highest
            d.line([(left, y), (right, y)], BASE if v == 0 else GRID)
            d.text(left - 14, y + 6, '%d%s' % (v, unit), 17, SECOND, 'end')

    def columns(left: float, right: float, highest: int, items) -> None:
        slot = (right - left) / len(items)
        for i, (value, label, color, lines) in enumerate(items):
            c, h = left + slot * (i + 0.5), (bottom - top) * value / highest
            d.column(c - 18, bottom, bottom - h, 36, color)
            d.text(c, bottom - h - 12, label, 19, anchor='middle', weight=600, halo=value > 0.88 * highest)
            for k, line in enumerate(lines):
                d.text(c, bottom + 30 + 24 * k, line, 17, SECOND, 'middle')

    return panel, columns


def speed_and_answers(n: dict) -> None:
    d = Drawing(1200, 560, 'Prefill throughput and far-context QA accuracy')
    panel, columns = panels(d)
    panel(92, 560, 'Prefill throughput holds up', 'tok/s, averaged over the whole context', 800, 200, '')
    columns(92, 560, 800, [(n['speed'][t], '%.0f' % n['speed'][t], BLUE, [format(t, ','), 'tokens']) for t in verify.LENGTHS])
    panel(700, 1168, 'Accuracy comes from the fetched KV', 'Far-context QA, greedy decoding, scored automatically', 100, 25, '%')
    percent = lambda pair: 100 * pair[0] / pair[1]
    columns(700, 1168, 100, [
        (percent(n['new']), '%.0f%%' % percent(n['new']), BLUE, ['524,288 tokens', '%d questions' % n['new'][1]]),
        (percent(n['far']), '%.0f%%' % percent(n['far']), BLUE, ['1,048,576 tokens', '%d questions' % n['far'][1]]),
        (percent(n['nothing']), '%.0f%%' % percent(n['nothing']), GRAY, ['same %d questions,' % n['nothing'][1], 'KV fetch disabled'])])
    d.save('prefill-and-accuracy.svg')


def decode(n: dict) -> None:
    d = Drawing(1200, 560, 'Decode throughput and far-context QA accuracy of the settings of ask')
    panel, columns = panels(d)
    names = {'v01': ['settings', 'of v0.1'], 'plain': ['v0.2,', 'release'], 'strict': ['strict,', 'patched'], 'default': ['v0.2,', 'patched']}
    panel(92, 560, 'Decode at 1,048,576 tokens', 'tok/s after the first token; llama.cpp as released, or patched', 120, 30, '')
    columns(92, 560, 120, [(n['decode'][k][0], '%.0f' % n['decode'][k][0], BLUE, names[k]) for k in names])
    panel(700, 1168, 'Far questions right', '198 questions; v0.2 and plain RAG also read the text of 8 windows', 100, 25, '%')
    percent = lambda right: 100 * right / n['far'][1]
    columns(700, 1168, 100, [(percent(n['decode'][k][1]), '%.0f%%' % percent(n['decode'][k][1]), BLUE, names[k]) for k in names]
            + [(percent(n['rag']), '%.0f%%' % percent(n['rag']), ORANGE, ['plain RAG,', '8 windows'])])
    d.save('decode.svg')


if __name__ == '__main__':
    numbers, _, problems = verify.measure()
    if problems:
        sys.exit('\n'.join(problems))
    gpu_memory(numbers)
    speed_and_answers(numbers)
    decode(numbers)
