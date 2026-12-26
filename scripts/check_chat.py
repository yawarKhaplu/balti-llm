"""Check the local API in process with a real adapter and a short generation."""
import tempfile
from pathlib import Path
import os
import api

original = api.reply
api.reply = lambda *args: original(*args,limit=8)
with tempfile.TemporaryDirectory() as temp:
    root = Path.cwd()
    os.chdir(temp)
    try:
        Path('runs').mkdir()
        q = api.Query(task='english-balti_roman',text='Hello')
        result = api.chat(q)
        print('Sample output',repr(result['answer']),flush=True)
        assert result['answer']
        item = api.Correction(task=q.task,question=q.text,answer=result['answer'],correction='test only')
        assert api.feedback(item)['saved']
        assert Path('runs/feedback.jsonl').is_file()
    finally:
        os.chdir(root)
print('Generation and local feedback passed.')
