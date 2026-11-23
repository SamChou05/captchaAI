"""Report literal coverage only for the designated original training applicants."""

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from narrative_coverage import REVISION, literal_match, pinned_text


def main():
    ids = json.load(sys.stdin)
    root = Path(__file__).resolve().parents[1] / '.local' / 'formfactory' / REVISION / 'data'
    gold = json.loads(pinned_text(root, 'data1/real_estate_rental_applications.json'))
    prose = re.split(r'^(\d+)\.\s+', pinned_text(root, 'data2/real_estate_rental_applications.txt'), flags=re.MULTILINE)
    assert list(map(int, prose[1::2])) == list(range(1, len(gold) + 1))
    assert len(ids) == len(set(ids)) == 23 and all(1 <= i <= len(gold) for i in ids)
    cases = {}
    by_field = {}
    for i in ids:
        matches = {k: literal_match(k, v, prose[2*i]) for k, v in gold[i-1].items()}
        cases[i] = {'present': sum(v is True for v in matches.values()),
                    'absent': sum(v is False for v in matches.values()),
                    'empty': sum(v is None for v in matches.values())}
        for field, match in matches.items():
            bucket = by_field.setdefault(field, {'present': 0, 'absent': 0, 'empty': 0})
            bucket['empty' if match is None else 'present' if match else 'absent'] += 1
    json.dump({'cases': cases, 'byField': by_field}, sys.stdout)


if __name__ == '__main__':
    main()
