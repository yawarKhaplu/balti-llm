import argparse, json, random, gc
from pathlib import Path
from local_model import MODEL, load, reply

parser = argparse.ArgumentParser()
parser.add_argument('data',type=Path)
parser.add_argument('--model',type=Path,default=MODEL)
parser.add_argument('--per-task',type=int,default=1)
parser.add_argument('--split',choices=['validation','test'],default='test')
parser.add_argument('--tokens',type=int,default=96)
args = parser.parse_args()
rows = []
counts = {}
for line in (args.data/(args.split+'.jsonl')).read_text(encoding='utf8').splitlines():
    r = json.loads(line)
    task = r['task']
    if task=='mono' or counts.get(task,0)>=args.per_task:
        continue
    counts[task] = counts.get(task,0)+1
    rows.append(dict(task=task,prompt=r['prompt'],reference=r['answer']))
for label,adapter in [('base',None),('adapter',args.model)]:
    tok,model = load(adapter)
    for i,row in enumerate(rows):
        row[label] = reply(tok,model,row['task'],row['prompt'],limit=args.tokens)
        print(label,i+1,flush=True)
    del model
    gc.collect()
rng = random.Random(42)
folder = args.model/'evaluation'/args.split
folder.mkdir(parents=True,exist_ok=True)
with (folder/'review.jsonl').open('w',encoding='utf8') as review:
    for i,row in enumerate(rows):
        a,b = rng.sample(['adapter','base'],2)
        item = dict(id=i,task=row['task'],prompt=row['prompt'],A=row[a],B=row[b],winner='',notes='')
        row.update(id=i,A_identity=a)
        print(json.dumps(item,ensure_ascii=False),file=review)
(folder/'results.json').write_text(json.dumps(dict(tokens=args.tokens,rows=rows),ensure_ascii=False,indent=2),encoding='utf8')
summary = dict(split=args.split,prompts=len(rows),tasks=counts,max_new_tokens=args.tokens,
               identical_outputs=sum(r['base']==r['adapter'] for r in rows),
               native_review='pending')
(args.model/'evaluation-summary.json').write_text(json.dumps(summary,indent=2))
