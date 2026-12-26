"""Run a frozen, paired baseline against the base model and an adapter."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import re
from time import monotonic
import unicodedata

from local_model import BASE, load, reply

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('--model', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--suite', type=Path, help='Reuse a frozen suite for comparison')
args = parser.parse_args()
output = args.output
output.mkdir(parents=True, exist_ok=True)
seed = 42
limit = 48
test = args.data / 'test.jsonl'
if args.suite:
    suite = json.loads(args.suite.read_text(encoding='utf8'))
else:
    rows = [json.loads(line) for line in test.read_text(encoding='utf8').splitlines()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    counts = Counter()
    suite = []
    for row in rows:
        task = row['task']
        if task == 'mono' or counts[task] >= 3:
            continue
        counts[task] += 1
        suite.append({key: row[key] for key in ('task', 'prompt', 'answer')})
    # Closed-loop chat regression from the user's demonstration.
    for prompt in ('chenaa lay', 'tk youtaa', 'yang zaree', 'khang ga na in'):
        suite.append(dict(task='chat', prompt=prompt, answer=None, conversation='roman-regression'))
    for index, row in enumerate(suite, 1):
        row['id'] = index

def save(name, value):
    (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')

def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

save('suite.json', suite)
save('metadata.json', dict(dataset=json.loads((args.data/'manifest.json').read_text())['sha256'],
    test_sha256=digest(test), suite_sha256=digest(output/'suite.json'), seed=seed,
    max_new_tokens=limit, decoding='greedy', base_revision=(BASE/'revision.txt').read_text().strip(),
    adapter_sha256=digest(args.model/'adapter_model.safetensors'),
    training=json.loads((args.model/'training.json').read_text())))
tokenizer, model = load(args.model)
with (output/'outputs.jsonl').open('w', encoding='utf8', buffering=1) as results:
    for label in ('base', 'adapter'):
        history = []
        with model.disable_adapter() if label == 'base' else nullcontext():
            for row in suite:
                context = history if row.get('conversation') else []
                stats = {}
                started = monotonic()
                answer = reply(tokenizer, model, row['task'], row['prompt'], context,
                               limit=limit, stats=stats, enforce_script=False)
                elapsed = round(monotonic()-started, 3)
                letters = [char for char in answer if char.isalpha()]
                task = row['task']
                expected = 'ARABIC' if task in ('chat_urdu', 'balti_urdu-urdu') or task.endswith('-balti_urdu') else 'LATIN'
                words = re.findall(r'[^\W_]+', answer.casefold())
                normalize = lambda text: ' '.join(text.casefold().split())
                result = dict(id=row['id'], model=label, answer=answer, elapsed_s=elapsed, **stats,
                    script_ok=bool(letters) and all(unicodedata.name(char, '').startswith(expected+' ') for char in letters),
                    repeated=any(words[i:i+n]*3 == words[i:i+3*n]
                                 for n in (1,2,3) for i in range(len(words)-3*n+1)),
                    refusal=bool(re.search(r"\b(?:cannot|can't|unable to) (?:provide|translate|help|assist)\b", answer, re.I)),
                    exact=None if row['answer'] is None else normalize(answer)==normalize(row['answer']))
                print(json.dumps(result, ensure_ascii=False), file=results)
                if row.get('conversation'):
                    history.extend([dict(role='user',content=row['prompt']),dict(role='assistant',content=answer)])
                print(label, row['id'], flush=True)
