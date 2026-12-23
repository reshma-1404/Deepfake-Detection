"""
backend/api/database.py
========================
SQLAlchemy database engine and session management for the FastAPI backend.

WHY SQLALCHEMY?
----------------
SQLAlchemy provides:
  - A Python-level ORM so models are defined as classes, not raw SQL
  - Safe parameterised queries -- no SQL injection risk
  - Easy migration path from SQLite (development) to PostgreSQL (production)
    by only changing the connection URL in config.py

DATABASE
---------
This module uses SQLite, which requires NO external database server and
stores data in a single file on disk.  This is appropriate for:
  - Development and testing
  - Research / single-user deployments
  - Demonstration purposes

The database path is read from Settings.db_path (config.py).

USAGE
------
  # In FastAPI endpoints (dependency injection pattern):
  from backend.api.database import get_db_session
  from fastapi import Depends
  from sqlalchemy.orm import Session

  @app.get("/example")
  def example(db: Session = Depends(get_db_session)):
      records = db.query(SomeModel).all()

  # To initialise tables (called once at startup):
  from backend.api.database import create_all_tables
  create_all_tables()

  # To use a custom database URL (e.g. in tests):
  from backend.api.database import get_engine, get_session_factory
  engine = get_engine("sqlite:///test.db")
"""

import pathlib
import logging
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker, DeclarativeBase

from backend.api.config import settings

logger = logging.getLogger(__name__)


# ==============================================================================
# Declarative base -- all ORM models inherit from this
# ==============================================================================

class Base(DeclarativeBase):
    """
    Base class for all SQLAlchemy ORM models.

    Using DeclarativeBase (SQLAlchemy 2.x style) rather than the older
    declarative_base() function.  Models in models.py inherit from this.
    """
    pass


# ==============================================================================
# Engine factory
# ==============================================================================

def get_engine(db_url: str | None = None):
    """
    Create and return a SQLAlchemy engine.

    Parameters
    ----------
    db_url : str | None
        SQLAlchemy connection URL.  Defaults to the value in settings.db_path
        (a SQLite file).

    The function ensures the parent directory of a SQLite file exists before
    trying to create the engine.

    Returns
    -------
    sqlalchemy.engine.Engine
    """
    if db_url is None:
        # Build the SQLite URL from the configured path.
        # Ensure the parent directory exists so SQLite can create the file.
        db_path = pathlib.Path(settings.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db_url = f"sqlite:///{db_path}"

    engine = create_engine(
        db_url,
        echo=settings.db_echo,
        # connect_args for SQLite: enable foreign key constraints
        # (SQLite disables them by default for backwards compatibility)
        connect_args={"check_same_thread": False}
        if "sqlite" in db_url else {},
    )

    # Enable WAL (Write-Ahead Logging) for SQLite -- better concurrent reads
    if "sqlite" in db_url:
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    logger.debug("Database engine created: %s", db_url)
    return engine


# ==============================================================================
# Session factory
# ==============================================================================

def get_session_factory(engine=None) -> sessionmaker:
    """
    Create a session factory bound to the given engine.

    If no engine is supplied, the default engine from settings is used.
    Pass a custom engine in tests to use a temporary in-memory or temp-file db.
    """
    if engine is None:
        engine = get_engine()
    return sessionmaker(
        bind=engine,
        autocommit=False,   # we manage transactions manually
        autoflush=False,    # flush only on commit; avoids unexpected DB writes
        expire_on_commit=False,  # keep attribute values accessible after commit
    )


# ==============================================================================
# Module-level defaults (used by the FastAPI app at runtime)
# ==============================================================================

# These are created once when the module is first imported.
# Tests override them by passing a custom engine/session_factory to
# the helper functions.
_default_engine         = None
_default_session_factory = None


def _get_default_engine():
    """Lazy-initialise the default engine (avoids creating the DB file on import)."""
    global _default_engine
    if _default_engine is None:
        _default_engine = get_engine()
    return _default_engine


def _get_default_session_factory():
    global _default_session_factory
    if _default_session_factory is None:
        _default_session_factory = get_session_factory(_get_default_engine())
    return _default_session_factory


# ==============================================================================
# Table creation
# ==============================================================================

def create_all_tables(engine=None) -> None:
    """
    Create all tables defined in ORM models (if they don't already exist).

    This is idempotent -- calling it multiple times is safe.
    SQLAlchemy uses CREATE TABLE IF NOT EXISTS internally.

    Parameters
    ----------
    engine : SQLAlchemy Engine | None
        Defaults to the module-level default engine.
    """
    if engine is None:
        engine = _get_default_engine()

    # Import here to avoid a circular import (models.py imports Base from here)
    from backend.api import models as _  # noqa: F401  -- registers all models

    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created (or already exist).")


# ==============================================================================
# FastAPI dependency
# ==============================================================================

def get_db_session(
    session_factory: sessionmaker | None = None,
) -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields one database session per request and
    closes it when the request is finished.

    Usage in an endpoint:
        from backend.api.database import get_db_session
        from fastapi import Depends

        @router.get("/example")
        def example_endpoint(db: Session = Depends(get_db_session)):
            ...

    In tests, supply a custom session_factory to use a temp database:
        from backend.api.database import get_session_factory
        factory = get_session_factory(test_engine)

        app.dependency_overrides[get_db_session] = lambda: get_db_session(factory)
    """
    if session_factory is None:
        session_factory = _get_default_session_factory()

    db = session_factory()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
