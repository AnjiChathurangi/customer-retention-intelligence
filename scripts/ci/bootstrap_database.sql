-- Initialize the isolated CI database.
-- These credentials are exclusively for temporary CI testing.

CREATE ROLE retention_owner
    WITH LOGIN
    PASSWORD 'ci_owner_password'
    NOSUPERUSER
    NOCREATEDB
    NOCREATEROLE;

CREATE ROLE retention_app
    WITH LOGIN
    PASSWORD 'ci_app_password'
    NOSUPERUSER
    NOCREATEDB
    NOCREATEROLE;

ALTER DATABASE customer_retention_test
    OWNER TO retention_owner;

REVOKE ALL ON DATABASE customer_retention_test
    FROM PUBLIC;

GRANT CONNECT ON DATABASE customer_retention_test
    TO retention_app;

CREATE SCHEMA retention
    AUTHORIZATION retention_owner;

GRANT USAGE ON SCHEMA retention
    TO retention_app;