-- The read-only user for `perfhound ask` (D86). The AI's SQL runs as this user, so
-- Postgres itself refuses anything but reading: a DELETE fails with "permission denied"
-- however it is written. Each query also stops after a few seconds (set by the
-- connection in analytics.py, and here as the default).
-- Users are shared by all databases on this Postgres server, so create it only once.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'perfhound_reader') THEN
        CREATE ROLE perfhound_reader LOGIN;
    END IF;
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO perfhound_reader', current_database());
END $$;
GRANT USAGE ON SCHEMA public TO perfhound_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO perfhound_reader;
-- Tables added by later migrations become readable too.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO perfhound_reader;
ALTER ROLE perfhound_reader SET default_transaction_read_only = on;
ALTER ROLE perfhound_reader SET statement_timeout = '5s';
