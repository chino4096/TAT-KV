"""Fetches the minutes used for the measurements from the public API of the National Diet Library of Japan.

    python fetch_diet_minutes.py minutes.txt            # about 1,050,000 tokens, 22 meetings
    python fetch_diet_minutes.py minutes.txt --half     # about 520,000 tokens (the same text, first half)

The text itself is not part of this repository. The library asks users to avoid heavy access, so the script waits
five seconds between two requests and keeps what it has fetched in a folder (--cache).
https://kokkai.ndl.go.jp/api.html
"""
import argparse
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

MEETINGS = [
    '122205261X00220261013',
    '122205261X00320261014',
    '122215261X00120261016',
    '122215261X00220261019',
    '122204260X00220261023',
    '122214260X00220261027',
    '122204080X00220261023',
    '122214080X00220261027',
    '122204260X00520261111',
    '122204080X00420261030',
    '122204260X00420261030',
    '122214260X00320261105',
    '122204080X00520261106',
    '122214260X00520261112',
    '122204080X00620261113',
    '122214080X00420261117',
    '122214080X00520261119',
    '122204080X00720261120',
    '122204080X00820261125',
    '122214080X00620261126',
    '122214080X00820261203',
    '122214080X00920261208',
]
LATE_START = ('122215261X00120261016', 3516)   # the measured text leaves out the opening of this meeting (characters)
CHARACTERS = {'half': 1025749, 'full': 2066125}          # cut here: 524,288 and 1,048,576 tokens of the measured model


def fetch(issue: str, cache: Path) -> dict:
    file = cache / (issue + '.json')
    if not file.exists():
        query = urllib.parse.urlencode({'issueID': issue, 'recordPacking': 'json', 'maximumRecords': 1})
        request = urllib.request.Request('https://kokkai.ndl.go.jp/api/meeting?' + query, headers={'User-Agent': 'tatkv-example/0.1'})
        data = urllib.request.urlopen(request, timeout=90).read()
        json.loads(data.decode('utf-8'))
        file.write_bytes(data)
        time.sleep(5)
    return json.loads(file.read_text('utf-8'))['meetingRecord'][0]


def speeches(meeting: dict) -> list:
    """Speeches only, in order: no list of members (number 0), no ruled lines, NFKC-normalised."""
    out = []
    for speech in meeting['speechRecord']:
        if int(speech['speechOrder']) == 0:
            continue
        lines = [re.sub(r'[ \t]+', ' ', x).strip() for x in unicodedata.normalize('NFKC', speech['speech']).replace('\r', '').split('\n')]
        lines = [x for x in lines if x and not re.fullmatch(r'[─━―\-—_=\s]+', x)]
        if lines:
            out.append('\n'.join(lines))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('output')
    p.add_argument('--half', action='store_true')
    p.add_argument('--cache', default='minutes-cache')
    a = p.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    length = CHARACTERS['half' if a.half else 'full']
    text = ''
    for issue in MEETINGS:
        if len(text) >= length:
            break
        meeting = fetch(issue, cache)
        print(issue, meeting['date'], meeting['nameOfHouse'], meeting['nameOfMeeting'], meeting['issue'], flush=True)
        part = '\n\n'.join(speeches(meeting)) + '\n\n'
        if issue == LATE_START[0]:
            text, part = text[:-1], part[LATE_START[1]:]
        text += part
    Path(a.output).write_text(text[:length], 'utf-8', newline='\n')
    print('%s: %d characters' % (a.output, min(length, len(text))))


if __name__ == '__main__':
    main()
