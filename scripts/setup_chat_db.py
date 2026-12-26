import secrets
import hashlib
import json
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from chat_store import CONFIG, connect

database = 'baltiai'
role = 'baltiai_app'
admin = dict(host='127.0.0.1', user='postgres', connect_timeout=5)
if not CONFIG.exists():
    password = secrets.token_urlsafe(32)
    with psycopg.connect(dbname='postgres', autocommit=True, **admin) as conn:
        if conn.execute('SELECT 1 FROM pg_roles WHERE rolname=%s', (role,)).fetchone():
            raise SystemExit('baltiai_app already exists. Restore runs/chat-db.dsn or configure BALTI_DATABASE_URL.')
        conn.execute(sql.SQL('CREATE ROLE {} LOGIN PASSWORD {}').format(
            sql.Identifier(role), sql.Literal(password)))
        CONFIG.parent.mkdir(exist_ok=True)
        CONFIG.write_text(make_conninfo(host='127.0.0.1', dbname=database, user=role,
                                        password=password), encoding='utf8')

with psycopg.connect(dbname='postgres', autocommit=True, **admin) as conn:
    if not conn.execute('SELECT 1 FROM pg_database WHERE datname=%s', (database,)).fetchone():
        conn.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(database)))

with psycopg.connect(dbname=database, **admin) as conn:
    conn.execute(Path('scripts/chat_schema.sql').read_text(encoding='utf8'))
    legacy = Path('runs/feedback.jsonl')
    if legacy.exists():
        imported = 0
        for i, line in enumerate(legacy.read_text(encoding='utf8').splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            key = hashlib.sha256(f'{i}:{line}'.encode()).hexdigest()
            imported += conn.execute(
                '''INSERT INTO chat_corrections (task, question, answer, correction, legacy_key)
                   VALUES (%s,%s,%s,%s,%s) ON CONFLICT (legacy_key) DO NOTHING''',
                (item['task'], item['question'], item['answer'], item['correction'], key)).rowcount
        print(f'Imported {imported} legacy corrections')

with connect() as conn:
    conn.execute('SELECT id FROM chat_turns LIMIT 0')
print('BaltiAI PostgreSQL database ready')
