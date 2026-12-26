import argparse
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4
from local_model import load, reply, tasks, MODEL, BASE

parser = argparse.ArgumentParser()
parser.add_argument('--model',default=MODEL)
parser.add_argument('--task',choices=tasks,default='chat')
args = parser.parse_args()
tok,model = load(args.model)
print(f'Loaded adapter: {args.model}')
store = None
if os.environ.get('BALTI_DATABASE_URL') or Path('runs/chat-db.dsn').is_file():
    import chat_store as store
revision = (BASE/'revision.txt').read_text().strip()
session_id = uuid4()
history = []
while True:
    try:
        text = input('You> ').strip()
    except EOFError:
        break
    if text == '/quit':
        break
    if text == '/reset':
        history.clear()
        session_id = uuid4()
        continue
    if text:
        stats = {}
        started = monotonic()
        if store:
            turn_id = store.start_turn(session_id,args.task,text,str(args.model),revision)
        try:
            answer = reply(tok,model,args.task,text,history,stats=stats)
        except ValueError as error:
            if store:
                store.finish_turn(turn_id,round((monotonic()-started)*1000),stats=stats,error=str(error))
            print(f'BaltiAI: {error}')
            continue
        except Exception as error:
            if store:
                store.finish_turn(turn_id,round((monotonic()-started)*1000),error=type(error).__name__)
            raise
        if store:
            store.finish_turn(turn_id,round((monotonic()-started)*1000),answer=answer,stats=stats)
        print('BaltiAI>',answer)
        history.extend([dict(role='user',content=text),dict(role='assistant',content=answer)])
