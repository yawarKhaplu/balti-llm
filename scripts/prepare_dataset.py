import hashlib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from openpyxl import load_workbook

source = Path(sys.argv[1] if len(sys.argv)>1 else 'data/raw/source.xlsx')
digest = hashlib.sha256(source.read_bytes()).hexdigest()
out = Path('data/processed') / digest[:12]
out.mkdir(exist_ok=True, parents=True)
snapshot = source.with_name(digest[:12]+'.xlsx')
if not snapshot.exists():
    snapshot.write_bytes(source.read_bytes())
counts = Counter()
rows = []
owner = {}
parents = {}

def root(k):
    while parents[k] != k:
        k = parents[k]
    return k

def clean(v):
    v = str(v or '').strip()
    return '' if re.fullmatch(r'<.*>|-|n/a|null|tbd|none', v, re.I) else v

(out/'audit.jsonl').write_text('')
book = load_workbook(snapshot, read_only=True, data_only=True)
for kind, sheet in zip(['parallel','chat','mono'],book.worksheets[1:4]):
    it = sheet.values
    headers = next(it)
    assert 'consent' in headers and 'id' in headers
    for n, values in enumerate(it,2):
        d = defaultdict(str, zip(headers,map(clean,values)))
        if not any(values[1:]) or d['id']=='EX':
            continue
        key = f'{kind}:{n}'
        counts[kind] += 1
        status = 'reviewed' if re.fullmatch('R[0-9]+',d['reviewer_id']) else 'unverified'
        if d['consent'].lower()!='yes':
            status = 'pending'
        elif d['reviewer_id'] and status!='reviewed':
            status = 'malformed'
        elif kind=='mono' and d['source'].lower()!='own writing':
            status = 'source_pending'
        counts[kind+'_'+status] += 1
        record = dict(key=key, original=d['id'], dialect=d['dialect'], status=status)
        with (out/'audit.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(record,ensure_ascii=False),file=f)
        if status not in ('reviewed','unverified'):
            continue
        examples = []
        if kind=='parallel':
            for a,b in [('english','balti_urdu'),('urdu','balti_urdu'),('english','balti_roman'),
                        ('balti_roman','balti_urdu'),('balti_roman','english'),('balti_urdu','urdu')]:
                if d[a] and d[b]:
                    examples.append((a+'-'+b,d[a],d[b]))
        elif kind=='chat':
            for suffix in ('','_urdu'):
                a,b = d['user_message_balti'+suffix],d['assistant_reply_balti'+suffix]
                if a and b:
                    examples.append(('chat'+suffix,a,b))
        elif d['text_balti']:
            examples.append(('mono','',d['text_balti']))
        parents[key] = key
        for task,a,b in examples:
            for value in (a,b):
                if value:
                    prev = owner.setdefault(' '.join(value.casefold().split()),key)
                    parents[root(key)] = root(prev)
        rows.append((record,examples))

groups = defaultdict(list)
seen = {}
for record, examples in rows:
    for task,a,b in examples:
        item = (task,a,b)
        if item in seen:
            seen[item]['sources'].append(record)
            continue
        row = dict(task=task, prompt=a, answer=b, sources=[record])
        seen[item] = row
        groups[root(record['key'])].append(row)
rng = random.Random(42)
parts = dict(train=[],validation=[],test=[])
for kind in ('parallel','chat','mono'):
    keys = [k for k in sorted(groups) if k.startswith(kind)]
    rng.shuffle(keys)
    size = round(len(keys)*.1)
    for i,k in enumerate(keys):
        split = 'test' if i<size else 'validation' if i<2*size else 'train'
        parts[split].extend(groups[k])
        counts[split+'_groups'] += 1
for name,part in parts.items():
    rng.shuffle(part)
    counts[name] = len(part)
    with (out/(name+'.jsonl')).open('w',encoding='utf8') as f:
        for row in part:
            print(json.dumps(row,ensure_ascii=False),file=f)
manifest = dict(sha256=digest,seed=42,counts=counts,sheets=book.sheetnames)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(out,counts)
