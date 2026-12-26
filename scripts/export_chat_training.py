import argparse
import json
from pathlib import Path

from chat_store import connect

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, default=Path('runs/chat-training-candidates.jsonl'))
args = parser.parse_args()
with connect() as conn:
    rows = conn.execute(
        '''SELECT DISTINCT ON (task, question, correction) task, question, correction, id
           FROM chat_corrections
           WHERE training_consent AND approved_at IS NOT NULL
           ORDER BY task, question, correction, id''').fetchall()

args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w', encoding='utf8') as output:
    for task, question, correction, source_id in rows:
        record = dict(task=task, prompt=question, answer=correction, correction_id=source_id)
        print(json.dumps(record, ensure_ascii=False), file=output)
print(f'Exported {len(rows)} approved corrections to {args.output}')
