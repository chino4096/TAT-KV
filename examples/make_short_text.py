"""Writes a made-up harbour log of 8,128 tokens, for a first short test. The seed is fixed, so every run gives the same text.

    python examples/make_short_text.py log.txt

Three things in it can be asked about: the new code word for the lamp room, the name of the brown dog, and where the spare key of
the clock tower hangs. A text this short needs the "geometry" line of README.md in config.json.
"""
import random
import sys
from pathlib import Path

DAYS = 131
SHIPS = 'Grey Heron,Blue Kettle,North Lantern,Old Compass,Paper Moon,Copper Bell,Silver Oar,Long Harvest,Little Anchor,Winter Rose,Red Thimble,Quiet Tide'.split(',')
PORTS = 'Norwick,Sandhaven,Eastmoor,Callow Bay,Fernport,Mill Island,Westerly,Stone Quay'.split(',')
CARGO = 'lemons,window glass,roof tiles,coffee,dried fish,copper wire,wool,paper,salt,oak planks,clay pots,lamp oil'.split(',')
WIND = 'a light wind from the south,a cold wind from the north-east,no wind at all,strong gusts from the west,a warm breeze from the land'.split(',')
WORK = ['The crane at pier %d got a new rope.', 'Pier %d was swept and washed.', 'Two planks of pier %d were replaced.', 'The lamp at the end of pier %d was cleaned.',
        'A net was found under pier %d and dried on the wall.', 'The steps at pier %d were painted green.']
FACTS = {25: 'The harbour office changed the code word for the lamp room. The new code word is amber kettle.',
         60: 'A brown dog without an owner was found in warehouse six. The dock workers named it Biscuit.',
         100: 'The spare key of the clock tower was moved. It now hangs behind the map of Fernport.'}


def log(days: int) -> str:
    r = random.Random(7)
    lines = ['Log of the harbour of Penmarrow\n']
    for day in range(1, days + 1):
        lines.append('Day %d. There was %s. The ship %s came in from %s at %d:%02d with %d crates of %s. %s %s\n' % (
            day, r.choice(WIND), r.choice(SHIPS), r.choice(PORTS), r.randint(5, 20), r.randrange(0, 60, 5), r.randint(20, 900), r.choice(CARGO),
            r.choice(WORK) % r.randint(1, 9), FACTS.get(day, '%d fishing boats stayed in the harbour.' % r.randint(2, 40))))
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    Path(sys.argv[1]).write_text(log(DAYS), 'utf-8', newline='\n')
    print('written:', sys.argv[1])