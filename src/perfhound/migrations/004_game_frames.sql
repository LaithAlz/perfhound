-- Game captures (D80): one run per capture, workload 'game'. Summary numbers (fps, lows,
-- stutters) go into run_metrics like every other run, so existing reports can read them.
-- The raw frame times are kept here, so a capture can be recomputed after a change to the
-- stutter rule or the trim, without the original CSV file.
CREATE TABLE game_frames (
    run_id      BIGINT  PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
    tool        TEXT    NOT NULL,  -- 'presentmon1' (also FrameView), 'presentmon2', 'mangohud'
    frame_ms    REAL[]  NOT NULL,  -- time between presents, one per frame (D79)
    display_ms  REAL[],            -- time between frames shown; NULL when the tool lacks it
    dropped     INT     NOT NULL   -- frames made but never shown
);
