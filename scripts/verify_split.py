import json,sys
from pathlib import Path
from collections import Counter

seen = set()
for name in ('train','validation','test'):
    rows = [json.loads(x) for x in (Path(sys.argv[1])/(name+'.jsonl')).read_text(encoding='utf8').splitlines()]
    keys = set()
    for row in rows:
        for source in row['sources']:
            assert source['status'] in ('reviewed','unverified')
            keys.add(('source',source['key']))
        for field in ('prompt','answer'):
            if row[field]:
                keys.add(('text',' '.join(row[field].casefold().split())))
    assert keys and not seen.intersection(keys)
    seen.update(keys)
    print(name,Counter(row['task'] for row in rows))
