"""Marks a short free answer (Japanese) against the expected answer. Only the first line that is not empty counts.

Numbers are first brought to one notation (三十六万七千円 = 36万7千円 = 367,000円). Then the form of the expected
answer decides which rule applies:

- date or time: all parts of the expected date (year, month, day, hour, minute) are there with the same value, and no
  other value for one of these parts stands beside it. An added year is fine. Fiscal years are not calendar years.
- quantity (a number with a known unit): every number with this unit has the expected value, sign included. "or more"
  and "within" may be left out, but may not turn into their opposite. The unit may be missing only if the answer is
  nothing but the number.
- everything else (names): the expected letters are there as they are, not negated, and not listed with other names.

The rules were fixed before the measurements at 524,288 and 1,048,576 tokens.
"""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

DIGIT = {k: str(v) for k, v in zip('〇零一二三四五六七八九', (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9))}
DIGIT.update({str(i): str(i) for i in range(10)})
SMALL = {'十': 10, '百': 100, '千': 1000}
LARGE = {'万': 10 ** 4, '億': 10 ** 8, '兆': 10 ** 12}
N = '0-9〇零一二三四五六七八九十百千万億兆'
ERA = dict(令和=2018, 平成=1988, 昭和=1925, 大正=1911, 明治=1867)

UNITS = sorted((
    '%ポイント,ポイント,%,割,ドル,ユーロ,円,銭,人日,人,名,件,社,所,国,県,都道府県,市町村,自治体,団体,法人,事業所,施設,店舗,病院,校,棟,戸,世帯,'
    '台,両,隻,機,基,本,枚,冊,点,個,回,回目,倍,位,度,歳,種類,品目,項目,事業,路線,便,区,地区,地域,地点,頭,匹,羽,キロ,キロメートル,メートル,'
    'センチ,ミリ,キロワット,メガワット,ギガワット,キロワット時,ワット,トン,万トン,キログラム,グラム,リットル,キロリットル,ヘクタール,平米,'
    '平方メートル,平方キロメートル,立米,立方メートル,ppm,マイクログラム,ミリグラム,ナノグラム,時間,分,秒,週間,週,日,か月,年,年度,月,時,問,項,条,'
    '章,号,節,款,次,期,拠点,市,町,村,州,階,部,通,園,院,隊,組,段,巻,発,世代,票,議席,席,床,杯,語,字,ページ,か条').split(','), key=lambda x: -len(x))
# words behind the unit: '+' at least, '-' at most, '=' about
BOUND = {'以上': '+', '超': '+', '超え': '+', '余り': '+', '強': '+', '以内': '-', '以下': '-', '未満': '-', '弱': '-', '台': '=', '程度': '=', '前後': '=', '間': '='}


def value(s: str):
    """The value of a number in digits, kanji or a mixture of both. None if it cannot be read (1.2.3)."""
    if not re.fullmatch(r'[%s]+(\.[%s]+)?' % (N, N), s):
        return None
    total, section, current = Decimal(0), Decimal(0), ''
    seen = False                                 # is there a number before 万, 億, 兆? Only if not, it counts as 1 (0万 stays 0)

    def number(c: str, otherwise: int) -> Decimal:
        return Decimal(c) if c.strip('.') else Decimal(otherwise)

    for ch in s:
        if ch in DIGIT or ch == '.':
            current += DIGIT.get(ch, '.')
            seen = True
        elif ch in SMALL:
            section += number(current, 1) * SMALL[ch]
            current = ''
            seen = True
        else:
            total += (section + number(current, 0) if seen else 1) * LARGE[ch]
            section, current, seen = Decimal(0), '', False
    return format((total + section + number(current, 0)).normalize(), 'f')


def canon(t: str, dot: str = '') -> str:
    """One notation for everything: numbers become [value]. `dot` replaces the middle dot between names."""
    t = re.sub(r'<\|[^|]*\|>', '', t).split('。')[0]
    t = unicodedata.normalize('NFKC', t).casefold()
    t = re.sub(r'[\[\]\s「」『』()・･"\'!?:…]', lambda m: '・' if m.group(0) in '・･' else '', t)
    t = t.replace('パーセント', '%').replace('米ドル', 'ドル').replace('元年', '一年')
    t = re.sub(r'(?<=[%s])[・.](?=[%s])' % (N, N), '.', t).replace('・', dot)
    t = re.sub(r'(?<=[0-9]),(?=[0-9]{3}(?![0-9]))', '', t)
    t = re.sub(r'(?<=[%s])[かカヶケヵ箇個](?=[所国条])' % N, '', t)
    t = re.sub(r'(?<=[%s])[かカヶケヵ箇](?=[月年])' % N, 'か', t)
    t = re.sub(r'(マイナス|[▲△−]|(?<![0-9a-z%s])-)(?=[%s])' % (N, N), '〓', t)
    t = re.sub(r'(〓?)([%s]+(?:\.[%s]+)*)' % (N, N), lambda m: '[%s%s]' % ('-' if m.group(1) else '', value(m.group(2)) or '?'), t)
    return re.sub(r'\]t(?![a-z0-9])', ']トン', re.sub(r'\]名(?![前目称簿字])', ']人', t))


DATE = re.compile(r'(?:(令和|平成|昭和|大正|明治)\[(\d+)\]|\[(\d{4})\])年(度)?(?:\[(\d+)\]月(?:\[(\d+)\]日)?)?|\[(\d+)\]月(?:\[(\d+)\]日)?')
TIME = re.compile(r'(午前|午後)?\[(\d+)\]時(?!間)(?:\[(\d+)\]分|(半))?')


def date(m) -> dict:
    era, in_era, western, fiscal, month1, day1, month2, day2 = m.groups()
    r = dict(y=(ERA[era] + int(in_era) if era else int(western)) if era or western else None, m=month1 or month2, d=day1 or day2)
    r['f'] = bool(fiscal) if r['y'] else None
    return {k: v for k, v in r.items() if v is not None}


def time(m) -> dict:
    half_day, hour, minute, half = m.groups()
    return dict(h=int(hour) + (12 if half_day == '午後' and int(hour) < 12 else 0), i=30 if half else int(minute or 0))


def cut(r: str):
    """Letters behind a number -> (unit, bound, rest). An unknown unit is None."""
    unit = next((x for x in UNITS if r.startswith(x)), None)
    r = r[len(unit or ''):]
    bound = next((x for x in sorted(BOUND, key=len, reverse=True) if r.startswith(x)), '')
    return unit, bound, r[len(bound):]


def kind(key: str) -> tuple:
    """The form of the expected answer."""
    k = canon(key)
    m = DATE.fullmatch(k)
    if m:
        return 'date', date(m)
    m = TIME.fullmatch(k)
    if m:
        return 'time', time(m)
    m = re.fullmatch(r'(?:約|およそ|おおよそ)?第?\[(-?[\d.]+)\](.*)', k)
    if m:
        unit, bound, rest = cut(m.group(2))
        if not rest and (unit or not m.group(2)):
            return 'quantity', m.group(1), unit, bound
    return 'name', k


NOT = re.compile(r'では?な[いくか]|じゃな[いくか]|ではあり|ではござい|でもな[いく]|以外|を除[いくき]')
APART = re.compile(r'[、,/;]|または|又は|あるいは|もしくは|若しくは|および|及び|ならびに|並びに')
# a day, year or minute that stands alone beside the date (the 10 in "July 9, 10")
ALONE = {
    'date': (('d', re.compile(r'\[(\d+)\]日(?![間目以前後分程])')), ('y', re.compile(r'\[(\d+)\]年(?![間目以前後分程度])'))),
    'time': (('i', re.compile(r'\[(\d+)\]分(?![間目以前後程のか])')),)}
# another name joined directly to the expected one (written ◎ here)
LISTED = re.compile(
    r'◎(?:や|とか|と(?!いう|いい|いっ|いた|なっ|なり|なる|なら|して|し|され|さら|する|すれ|の|も|は|よ[ばびん]|みら|みな|あり|ある|あっ|$|'
    r'言|呼|書|記|答|述|説明|紹介|思|考|見|定|称|名付|判|認|示|指|表|発言|報告|回答|推|予|決|題|伺|聞))|'
    r'[一-龥々ァ-ヶーa-z0-9\]](?:や|と|とか)◎|◎・|・◎')
ONLY = r'(?:答えは|正解は|それは)?(?:約|およそ|おおよそ|ほぼ|最大で?|平均で?|合計で?|計|総額)?第?\[%s\](?:です|でした|である|であります|だ)?[、,]?'


def right_date(a: str, form: str, want: dict) -> bool:
    pattern, read = (DATE, date) if form == 'date' else (TIME, time)
    found = [read(m) for m in pattern.finditer(a)]
    rest = pattern.sub('◇', a)

    def same(part: str, n: int) -> bool:         # a lone year may be written in an era
        return n == int(want[part]) or part == 'y' and n in {want['y'] - e for e in ERA.values()}

    if not any(all(f.get(part) == want[part] for part in want) for f in found):
        return False
    if any(part in f and f[part] != want[part] for f in found for part in want):
        return False
    return not any(part in want and not same(part, int(n)) for part, alone in ALONE[form] for n in alone.findall(rest))


def right_name(answer: str, a: str, name: str) -> bool:
    if name not in a or not all('◎' in x for x in APART.split(a.replace(name, '◎')) if x):
        return False
    return not LISTED.search(re.sub('・?'.join(map(re.escape, name)), '◎', canon(answer, '・')))


def right_quantity(a: str, number: str, unit, bound: str) -> bool:
    found = [(x, *cut(r)) for x, r in re.findall(r'\[(-?[\d.]+|\?)\]([^\[\]]*)', a)]
    if unit is None:
        same = [f for f in found if f[1] not in ('年', '年度', '月', '日', '時', '分')]
        return bool(same) and all(f[0] == number for f in same)
    same = [f for f in found if f[1] == unit]
    if not same:
        return bool(re.fullmatch(ONLY % re.escape(number), a))
    return all(f[0] == number and not (bound and f[2] and BOUND[bound] != BOUND[f[2]]) for f in same)


def right(answer: str, key: str) -> bool:
    """Is `answer` (one line) right, if `key` is expected?"""
    a, k = canon(answer or ''), kind(key)
    if not a or NOT.search(a) and not NOT.search(canon(key)):
        return False
    if k[0] in ('date', 'time'):
        return right_date(a, k[0], k[1])
    if k[0] == 'name':
        return right_name(answer, a, k[1])
    return right_quantity(a, *k[1:])


def first_line(text: str) -> str:
    return next((x.strip() for x in text.split('\n') if x.strip()), '')
