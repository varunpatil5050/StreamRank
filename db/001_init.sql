-- StreamRank schema v001 (plan §12). Applied via `make migrate`.
BEGIN;

CREATE TABLE IF NOT EXISTS schema_migrations (
  version    TEXT PRIMARY KEY,
  applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS items (
  item_id       TEXT PRIMARY KEY,
  duration_s    REAL,
  category      TEXT[],
  first_seen_ts BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
  user_id       TEXT PRIMARY KEY,
  first_seen_ts BIGINT NOT NULL,
  cohort        TEXT
);

CREATE TABLE IF NOT EXISTS interactions (
  event_id    UUID PRIMARY KEY,
  user_id     TEXT NOT NULL REFERENCES users,
  item_id     TEXT NOT NULL REFERENCES items,
  event_type  TEXT NOT NULL,
  watch_ratio REAL,
  dwell_ms    BIGINT,
  session_id  TEXT NOT NULL,
  ts          BIGINT NOT NULL,
  source      TEXT NOT NULL CHECK (source IN ('log', 'replay', 'live'))
);
CREATE INDEX IF NOT EXISTS idx_interactions_user_ts ON interactions (user_id, ts);
CREATE INDEX IF NOT EXISTS idx_interactions_ts      ON interactions (ts);
CREATE INDEX IF NOT EXISTS idx_interactions_item_ts ON interactions (item_id, ts);

-- rule 1 enforced at the storage layer: a metric row cannot exist without its baseline
CREATE TABLE IF NOT EXISTS experiments (
  run_id                 TEXT PRIMARY KEY,
  model_name             TEXT NOT NULL,
  params_json            JSONB NOT NULL,
  metrics_json           JSONB NOT NULL,
  baseline_name          TEXT NOT NULL,
  baseline_metrics_json  JSONB NOT NULL,
  git_sha                TEXT NOT NULL,
  config_hash            TEXT NOT NULL,
  data_manifest_sha      TEXT NOT NULL,
  created_at             TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO schema_migrations (version) VALUES ('001') ON CONFLICT DO NOTHING;
COMMIT;
