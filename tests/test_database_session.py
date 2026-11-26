"""Tests for SQLAlchemy engine and session management."""

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from nexus_ai.db.session import (
    create_database_engine,
    create_session_factory,
)
from nexus_ai.settings import Settings


def test_create_database_engine() -> None:
    settings = Settings(_env_file=None)

    engine = create_database_engine(settings)

    try:
        assert isinstance(engine, Engine)
        assert engine.pool._pre_ping is True
    finally:
        engine.dispose()


def test_create_session_factory() -> None:
    settings = Settings(_env_file=None)
    engine = create_database_engine(settings)

    try:
        session_factory = create_session_factory(engine)

        with session_factory() as session:
            assert isinstance(session, Session)
            assert session.is_active
    finally:
        engine.dispose()
