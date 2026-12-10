-- 001_init: core schema.
--
-- Layout:
--   machines            stable hardware/OS identity, deduplicated by a hash of its info
--   experiments         a named group of runs (an A/A noise study, a sweep, a bisect)
--   runs                one measurement: one config, on one machine, of one subject
--   inference_requests  raw per-request data for inference runs (workload-specific)
--   run_metrics         per-run summaries in long format (workload-agnostic)
--
-- Raw data is kept forever so summaries can be recomputed. Percentiles cannot be
-- merged or averaged across runs, so storing only summaries would lose information.

CREATE TABLE machines (
    id           BIGSERIAL PRIMARY KEY,
    fingerprint  TEXT        NOT NULL UNIQUE,  -- sha256 prefix of canonical JSON of info
    info         JSONB       NOT NULL,
    first_seen   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE experiments (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT        NOT NULL UNIQUE,
    kind        TEXT        NOT NULL,          -- 'noise' | 'sweep' | 'bisect' | ...
    notes       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE runs (
    id             BIGSERIAL PRIMARY KEY,
    experiment_id  BIGINT      NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    machine_id     BIGINT      NOT NULL REFERENCES machines(id),
    workload       TEXT        NOT NULL CHECK (workload IN ('inference', 'game')),
    subject        TEXT        NOT NULL,       -- what is measured, e.g. 'llama.cpp@b12977', 'vllm@<sha>'
    config         JSONB       NOT NULL,       -- everything we chose: load mode, concurrency, lengths...
    config_key     TEXT        NOT NULL,       -- stable hash of config, groups comparable runs
    env            JSONB       NOT NULL,       -- volatile state we observed: power, thermal, load avg...
    repeat_idx     INT         NOT NULL DEFAULT 0,
    started_at     TIMESTAMPTZ NOT NULL,
    finished_at    TIMESTAMPTZ NOT NULL,
    wall_s         DOUBLE PRECISION NOT NULL  -- measured phase only, warmup excluded
);
CREATE INDEX runs_series_idx ON runs (subject, config_key, machine_id, started_at);
CREATE INDEX runs_experiment_idx ON runs (experiment_id);

CREATE TABLE inference_requests (
    run_id               BIGINT  NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    idx                  INT     NOT NULL,
    warmup               BOOLEAN NOT NULL,
    scheduled_offset_ms  DOUBLE PRECISION,  -- open loop: intended send time from run start
    send_lag_ms          DOUBLE PRECISION,  -- open loop: actual minus intended send time
    ttft_ms              DOUBLE PRECISION,
    e2e_ms               DOUBLE PRECISION,
    prompt_tokens        INT,
    output_tokens        INT,
    n_chunks             INT     NOT NULL,
    itl_ms               REAL[]  NOT NULL,  -- gaps between consecutive content chunks
    error                TEXT,
    PRIMARY KEY (run_id, idx)
);

CREATE TABLE run_metrics (
    run_id  BIGINT           NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name    TEXT             NOT NULL,     -- e.g. 'ttft_p50_ms', 'output_tok_s'
    value   DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (run_id, name)
);
CREATE INDEX run_metrics_name_idx ON run_metrics (name);
