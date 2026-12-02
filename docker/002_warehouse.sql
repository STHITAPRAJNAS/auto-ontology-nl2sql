-- Second database used as a real warehouse target (tables are loaded by tests / scripts).
CREATE DATABASE warehouse;
\connect warehouse
CREATE EXTENSION IF NOT EXISTS vector;
-- Non-superuser, no BYPASSRLS: the role queries run as, so row-level security is really enforced.
CREATE ROLE nl2sql_reader LOGIN PASSWORD 'reader_local' NOSUPERUSER NOBYPASSRLS;
GRANT CONNECT ON DATABASE warehouse TO nl2sql_reader;
GRANT USAGE ON SCHEMA public TO nl2sql_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO nl2sql_reader;
