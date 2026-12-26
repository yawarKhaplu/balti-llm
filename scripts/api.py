from local_model import load, reply, MODEL, tasks
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from threading import Lock
import json

app = FastAPI()
lock = Lock()
tok,model = load(MODEL)

class Turn(BaseModel):
    role: Literal['user','assistant']
    content: str = Field(min_length=1,max_length=4000)

class Query(BaseModel):
    task: str
    text: str = Field(min_length=1,max_length=4000)
    history: list[Turn] = Field(default_factory=list,max_length=20)

class Correction(BaseModel):
    task: str
    question: str
    answer: str
    correction: str = Field(min_length=1,max_length=4000)

@app.post('/chat')
def chat(q:Query):
    if q.task not in tasks:
        raise HTTPException(400,'Unsupported task')
    with lock:
        try:
            return {'answer':reply(tok,model,q.task,q.text,[x.model_dump() for x in q.history])}
        except ValueError as error:
            raise HTTPException(400,str(error)) from error

@app.post('/feedback')
def feedback(item:Correction):
    with lock, open('runs/feedback.jsonl','a',encoding='utf8') as f:
        print(item.model_dump_json(),file=f)
    return {'saved':True}
