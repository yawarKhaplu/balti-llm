"""Summarize paired baseline outputs and prepare blinded review rows."""
import argparse
import json
from pathlib import Path
import random
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
parser.add_argument('--metrics', type=Path, required=True)
parser.add_argument('--report', type=Path, required=True)
args = parser.parse_args()

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]

suite = read(args.run/'suite.json')
metadata = read(args.run/'metadata.json')
results = {(r['model'],r['id']): r for r in lines(args.run/'outputs.jsonl')}
models = ('base', 'adapter')
assert set(results) == {(model,row['id']) for model in models for row in suite}, 'Incomplete paired run'
training = metadata['training']
metrics = {row['step']: row for row in lines(args.metrics)}
best = metrics[training['best_step']]
last = metrics[max(metrics)]
held_out = [row for row in suite if not row.get('conversation')]
regression = [row for row in suite if row.get('conversation')]
report = [
    '# BaltiAI v0.0.1 evaluation baseline', '',
    '## Training and reproducibility', '',
    f'- Qwen3-0.6B revision `{metadata["base_revision"]}`.',
    f'- Adapter SHA-256 `{metadata["adapter_sha256"]}`.',
    f'- Dataset SHA-256 `{metadata["dataset"]}`.',
    f'- Held-out file SHA-256 `{metadata["test_sha256"]}`.',
    f'- Frozen suite SHA-256 `{metadata["suite_sha256"]}`.',
    f'- One epoch, {training["train_examples"]:,} eligible examples after length filtering, '
    f'{last["step"]:,} optimizer steps, LoRA rank {training["rank"]} and learning rate {training["learning_rate"]}.',
    f'- Best checkpoint at step {best["step"]:,} with validation loss {best["validation_loss"]:.3f}. '
    f'Final validation loss was {last["validation_loss"]:.3f}. Validation used {training["validation_examples"]} examples.',
    '', '## Held-out comparison', '',
    f'Tested {len(held_out)} sampled prompts using the same native chat template and greedy decoding '
    f'with a {metadata["max_new_tokens"]}-token output cap. The script guard was disabled to measure raw model output. '
    'Sampling used seed 42 and up to three prompts per task.', '',
    '| Task | Model | Cases | Expected script | Exact reference match | Repetition | Refusal | Median latency |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |',
]
for task in sorted({row['task'] for row in held_out}) + ['All held-out']:
    for model in models:
        group = [results[model,row['id']] for row in held_out if task in (row['task'],'All held-out')]
        counts = [sum(r[key] is True for r in group) for key in ('script_ok','exact','repeated','refusal')]
        report.append(f'| {task} | {model} | {len(group)} | ' + ' | '.join(map(str,counts))
                      + f' | {median(r["elapsed_s"] for r in group):.2f} s |')
report += [
    '', 'Exact match ignores case and whitespace and can miss valid alternative wording or dialects. '
    'Script checks require every letter to use the expected script. Repetition flags a sequence of one to three '
    'words repeated at least three times consecutively. Refusal counts use an English phrase heuristic. '
    'Latency measures CPU generation in one process and may vary with system load.',
    '',
]
for model in models:
    group = [results[model,row['id']] for row in held_out]
    total = len(group)
    cap = sum(r['completion_tokens'] >= metadata['max_new_tokens'] for r in group)
    wrong_script = sum(not r['script_ok'] for r in group)
    empty = sum(not r['answer'] for r in group)
    report.append(f'- **{model}** reached the output cap on {cap}/{total} cases and returned '
                  f'{wrong_script}/{total} script failures, including {empty} empty replies.')
report += [
    '', '## Multi-turn Roman Balti regression', '',
    'Each model received its own previous replies. These familiar prompts measure the reported chat failure '
    'and are tracked separately from held-out results.', '',
    '| User message | Base reply | v0.0.1 reply |', '| --- | --- | --- |',
]
for row in regression:
    values = [row['prompt'], *(results[model,row['id']]['answer'] for model in models)]
    report.append('| ' + ' | '.join(v.replace('|','\\|').replace('\n',' / ') or '(empty)' for v in values) + ' |')
report += [
    '', '## Native-speaker review', '',
    'Pending. Review meaning, fluency, script and conversational relevance using the blinded file. '
    'Record a winner or tie and brief notes. Only the reviewer can determine whether responses are linguistically correct.',
    '', '## Compare the next version', '',
    'Reuse the frozen suite, decoding settings and evaluation scripts. Compare by task, including exact match, '
    'script adherence, repetition, refusal and native-speaker judgments. Keep the frozen suite out of training. '
    'The sample is small, particularly for conversation, so report counts alongside any gains.',
    '', 'Local artifacts in `runs/baseline-v0.0.1/` include the frozen suite, metadata, raw outputs and blinded review.',
    '', '```powershell',
    '.venv/Scripts/python scripts/evaluate_baseline.py data/processed/dbc679469cb5 --model runs/full/baltiai-0.0.1 --suite runs/baseline-v0.0.1/suite.json --output runs/baseline-replay',
    '.venv/Scripts/python scripts/report_baseline.py runs/baseline-replay --metrics runs/full/baltiai-0.0.1/metrics.jsonl --report runs/baseline-replay/report.md',
    '```',
]
rng = random.Random(42)
with (args.run/'review.jsonl').open('w', encoding='utf8') as review, \
     (args.run/'review-key.jsonl').open('w', encoding='utf8') as key:
    for row in suite:
        a,b = rng.sample(models,2)
        index = row['id']
        item = dict(id=index, task=row['task'], prompt=row['prompt'], reference=row['answer'],
                    A=results[a,index]['answer'], B=results[b,index]['answer'], winner='', notes='')
        print(json.dumps(item,ensure_ascii=False),file=review)
        print(json.dumps(dict(id=index,A=a,B=b)),file=key)
args.report.write_text('\n'.join(report)+'\n', encoding='utf8')
print(args.report)
