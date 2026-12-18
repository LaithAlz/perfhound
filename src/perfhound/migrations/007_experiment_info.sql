-- Facts about a whole study that no single run carries, e.g. which measure judged a
-- bisect (older bisects did not write it into their runs; their summary file has it).
ALTER TABLE experiments ADD COLUMN IF NOT EXISTS info JSONB NOT NULL DEFAULT '{}';
