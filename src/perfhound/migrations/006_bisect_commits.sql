-- Every commit a bisect searched, oldest first (D98). The runs only name the commits that
-- were tested; the dashboard also needs where each sits in the range, to draw the window
-- of suspects halving at each step. Position 0 is the known-good commit, the last is the
-- known-bad one.
CREATE TABLE IF NOT EXISTS bisect_commits (
    experiment_id INT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    position INT NOT NULL,
    commit TEXT NOT NULL,
    PRIMARY KEY (experiment_id, position)
);
CREATE INDEX IF NOT EXISTS bisect_commits_by_commit ON bisect_commits (experiment_id, commit);
