-- 002: a run pulled from a GPU (Modal) can exist only once.
--
-- Runs pulled from files carry the file's unique id in env->>'remote_id' (see store.py).
-- This index makes Postgres itself refuse a second copy, so two `perfhound pull`s at the
-- same time can't both import the same file, and it makes the "already have it?" lookup
-- fast instead of scanning every run. Local runs have no remote_id (NULL), and a unique
-- index allows any number of NULLs, so they are unaffected.
CREATE UNIQUE INDEX runs_remote_id_idx ON runs ((env->>'remote_id'));
