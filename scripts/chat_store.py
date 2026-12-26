import os
from pathlib import Path

import psycopg

CONFIG = Path('runs/chat-db.dsn')


def connect():
    dsn = os.environ.get('BALTI_DATABASE_URL')
    if not dsn:
        dsn = CONFIG.read_text(encoding='utf8').strip()
    return psycopg.connect(dsn, connect_timeout=5)


def start_turn(session_id, task, question, model, revision):
    with connect() as conn:
        conn.execute('INSERT INTO chat_sessions (id) VALUES (%s) ON CONFLICT DO NOTHING',
                     (session_id,))
        return conn.execute(
            '''INSERT INTO chat_turns (session_id, task, question, model, revision)
               VALUES (%s,%s,%s,%s,%s) RETURNING id''',
            (session_id, task, question, model, revision)).fetchone()[0]


def finish_turn(turn_id, elapsed_ms, answer=None, stats=None, error=None):
    stats = stats or {}
    with connect() as conn:
        conn.execute(
            '''UPDATE chat_turns SET answer=%s, elapsed_ms=%s, prompt_tokens=%s,
               completion_tokens=%s, error=%s, finished_at=now() WHERE id=%s''',
            (answer, elapsed_ms, stats.get('prompt_tokens'), stats.get('completion_tokens'),
             error, turn_id))


def save_correction(item):
    with connect() as conn:
        return conn.execute(
            '''INSERT INTO chat_corrections (turn_id, task, question, answer, correction, training_consent)
               SELECT id, task, question, answer, %s, %s FROM chat_turns
               WHERE id=%s AND session_id=%s AND finished_at IS NOT NULL AND error IS NULL
               RETURNING id''',
            (item.correction, item.training_consent, item.turn_id, item.session_id)).fetchone()
