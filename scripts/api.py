from local_model import load, reply, BASE, MODEL, tasks
from chat_store import start_turn, finish_turn, save_correction, connect
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from threading import Lock
from uuid import UUID, uuid4
from time import monotonic
import logging
import psycopg
from review_api import router as review_router

app = FastAPI()
app.include_router(review_router)
lock = Lock()
tok,model = load(MODEL)
revision = (BASE/'revision.txt').read_text().strip()
logger = logging.getLogger('uvicorn.error')

class Turn(BaseModel):
    role: Literal['user','assistant']
    content: str = Field(min_length=1,max_length=4000)

class Query(BaseModel):
    session_id: UUID = Field(default_factory=uuid4)
    task: str
    text: str = Field(min_length=1,max_length=4000)
    history: list[Turn] = Field(default_factory=list,max_length=20)

class Correction(BaseModel):
    session_id: UUID | None = None
    turn_id: int | None = None
    task: str | None = None
    question: str | None = None
    answer: str | None = None
    correction: str = Field(min_length=1,max_length=4000)
    training_consent: bool = False

@app.exception_handler(psycopg.Error)
@app.exception_handler(FileNotFoundError)
async def database_error(request, error):
    from fastapi.responses import JSONResponse
    logger.error('Chat storage failed (%s)', type(error).__name__)
    return JSONResponse(status_code=503, content={'detail':'Local chat database is unavailable.'})

@app.post('/chat')
def chat(q:Query):
    started = monotonic()
    model_name = 'Qwen/Qwen3-0.6B' if q.task == 'qwen' else MODEL.as_posix()
    turn_id = start_turn(q.session_id, q.task, q.text, model_name, revision)
    stats = {}
    def elapsed():
        return round((monotonic()-started)*1000)
    try:
        if q.task != 'qwen' and q.task not in tasks:
            raise ValueError('Unsupported task')
        with lock:
            history = [turn.model_dump() for turn in q.history]
            if q.task == 'qwen':
                with model.disable_adapter():
                    answer = reply(tok,model,q.task,q.text,history,stats=stats)
            else:
                answer = reply(tok,model,q.task,q.text,history,stats=stats)
    except ValueError as error:
        finish_turn(turn_id, elapsed(), stats=stats, error=str(error))
        raise HTTPException(400,str(error)) from error
    except Exception as error:
        finish_turn(turn_id, elapsed(), error=type(error).__name__)
        raise
    finish_turn(turn_id, elapsed(), answer=answer, stats=stats)
    return {'answer':answer, 'session_id':q.session_id, 'turn_id':turn_id}

@app.post('/feedback')
def feedback(item:Correction):
    if item.turn_id is not None and item.session_id is not None:
        if not save_correction(item):
            raise HTTPException(404,'Chat reply not found in this session')
    elif item.turn_id is None and item.session_id is None and all(
            value is not None for value in (item.task,item.question,item.answer)):
        with connect() as conn:
            conn.execute(
                'INSERT INTO chat_corrections (task,question,answer,correction) VALUES (%s,%s,%s,%s)',
                (item.task,item.question,item.answer,item.correction))
    else:
        raise HTTPException(400,'Provide a session and turn ID for this correction')
    return {'saved':True}
