import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect

BACKEND = Path(__file__).resolve().parent.parent / "backend"


def _alembic(args, db_url):
    env = {**os.environ, "CV_AUTO_TRAINER_DB_URL": db_url, "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND, env=env, capture_output=True, text=True, timeout=120,
    )


def test_upgrade_creates_tables_and_is_idempotent(tmp_path):
    url = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
    r = _alembic(["upgrade", "head"], url)
    assert r.returncode == 0, r.stderr
    tables = set(inspect(create_engine(url)).get_table_names())
    assert {"tasks", "users", "alembic_version"} <= tables
    assert _alembic(["upgrade", "head"], url).returncode == 0


def test_downgrade_drops_tables(tmp_path):
    url = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
    assert _alembic(["upgrade", "head"], url).returncode == 0
    assert _alembic(["downgrade", "base"], url).returncode == 0
    assert "tasks" not in inspect(create_engine(url)).get_table_names()
