"""Shared fixtures."""

import psycopg
import pytest

from perfhound import db

TEST_DB = "perfhound_test"


@pytest.fixture()
def conn(monkeypatch):
    try:
        admin = psycopg.connect("postgresql:///postgres", autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("no local Postgres")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB}")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    monkeypatch.setenv("PERFHOUND_DSN", f"postgresql:///{TEST_DB}")
    c = db.connect()
    db.migrate(c)
    c.commit()  # so other connections (like the A/B runner's) see the tables
    yield c
    c.close()
