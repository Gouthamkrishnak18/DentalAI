"""Verified clinic information SQLite service (Phase 11).

Stores structured, exact clinic details (hours, fees, dentists, contacts) so changing
clinic data is retrieved deterministically instead of memorized by the language model.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class ClinicService:
    """Read-only/admin SQLite interface for verified clinic records."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS clinic_profile (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    verified_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dentists (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    qualifications TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    schedule TEXT
                );
                CREATE TABLE IF NOT EXISTS services (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    fee_display TEXT,
                    verified_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS operating_hours (
                    day_of_week TEXT PRIMARY KEY,
                    open_time TEXT,
                    close_time TEXT,
                    is_closed INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    def get_profile(self) -> dict[str, Any]:
        if not self.db_path.exists():
            return {}
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value, verified_at FROM clinic_profile").fetchall()
            return {r["key"]: {"value": r["value"], "verified_at": r["verified_at"]} for r in rows}

    def get_services(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, description, fee_display, verified_at FROM services ORDER BY name"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_operating_hours(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT day_of_week, open_time, close_time, is_closed FROM operating_hours"
            ).fetchall()
            return [dict(r) for r in rows]
