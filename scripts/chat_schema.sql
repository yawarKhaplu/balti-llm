CREATE TABLE IF NOT EXISTS chat_sessions (
    id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_turns (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES chat_sessions(id),
    task text NOT NULL,
    question text NOT NULL,
    answer text,
    model text NOT NULL,
    revision text NOT NULL,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    elapsed_ms integer,
    prompt_tokens integer,
    completion_tokens integer,
    error text
);
CREATE INDEX IF NOT EXISTS chat_turns_session_idx ON chat_turns (session_id, id);

CREATE TABLE IF NOT EXISTS chat_corrections (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    turn_id bigint REFERENCES chat_turns(id),
    task text NOT NULL,
    question text NOT NULL,
    answer text NOT NULL,
    correction text NOT NULL,
    training_consent boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now(),
    approved_at timestamptz,
    legacy_key text UNIQUE
);

GRANT SELECT, INSERT ON chat_sessions TO baltiai_app;
GRANT SELECT, INSERT, UPDATE ON chat_turns TO baltiai_app;
GRANT SELECT, INSERT ON chat_corrections TO baltiai_app;
GRANT USAGE ON SEQUENCE chat_turns_id_seq, chat_corrections_id_seq TO baltiai_app;
