import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix='/review')
review_file = Path('runs/baseline-v0.0.1/review.jsonl')
file_lock = Lock()


class Vote(BaseModel):
    winner: Literal['A', 'B', 'tie', 'both wrong']
    notes: str = Field(default='', max_length=4000)


def read_cases():
    if not review_file.is_file():
        raise HTTPException(404, 'The v0.0.1 review file is missing.')
    return [json.loads(line) for line in review_file.read_text(encoding='utf8').splitlines()
            if line.strip()]


@router.get('')
def list_cases():
    with file_lock:
        return read_cases()


@router.put('/{case_id}')
def save_vote(case_id: int, vote: Vote):
    with file_lock:
        cases = read_cases()
        case = next((row for row in cases if row['id'] == case_id), None)
        if case is None:
            raise HTTPException(404, 'Review case not found.')
        case.update(vote.model_dump())
        with NamedTemporaryFile(mode='w', encoding='utf8', dir=review_file.parent,
                                delete=False) as file:
            temporary_path = Path(file.name)
            for row in cases:
                print(json.dumps(row, ensure_ascii=False), file=file)
        try:
            temporary_path.replace(review_file)
        finally:
            temporary_path.unlink(missing_ok=True)
        return case
