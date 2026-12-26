import argparse
from local_model import load, reply, tasks, MODEL

parser = argparse.ArgumentParser()
parser.add_argument('--model',default=MODEL)
parser.add_argument('--task',choices=tasks,default='chat')
args = parser.parse_args()
tok,model = load(args.model)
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
        continue
    if text:
        answer = reply(tok,model,args.task,text,history)
        print('BaltiAI>',answer)
        history.extend([dict(role='user',content=text),dict(role='assistant',content=answer)])
