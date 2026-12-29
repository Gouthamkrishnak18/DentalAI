"""Verified clinic information SQLite service (Phase 11).

Stores structured, exact clinic details (hours, fees, dentists, contacts, payment,
insurance, emergency contact) so changing clinic data is retrieved deterministically
instead of memorized by the language model.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ClinicService:
    """SQLite interface for verified clinic records."""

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
                    name TEXT NOT NULL UNIQUE,
                    qualifications TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    schedule TEXT
                );
                CREATE TABLE IF NOT EXISTS services (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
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

    def upsert_profile_item(self, key: str, value: str, verified_at: str | None = None) -> None:
        self.initialize_schema()
        ts = verified_at or datetime.now(timezone.utc).date().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO clinic_profile (key, value, verified_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, verified_at=excluded.verified_at
                """,
                (key, value, ts),
            )

    def upsert_dentist(self, name: str, qualifications: str, specialty: str, schedule: str | None = None) -> None:
        self.initialize_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dentists (name, qualifications, specialty, schedule)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    qualifications=excluded.qualifications,
                    specialty=excluded.specialty,
                    schedule=excluded.schedule
                """,
                (name, qualifications, specialty, schedule),
            )

    def upsert_service(self, name: str, description: str, fee_display: str | None = None, verified_at: str | None = None) -> None:
        self.initialize_schema()
        ts = verified_at or datetime.now(timezone.utc).date().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO services (name, description, fee_display, verified_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    description=excluded.description,
                    fee_display=excluded.fee_display,
                    verified_at=excluded.verified_at
                """,
                (name, description, fee_display, ts),
            )

    def upsert_hours(self, day_of_week: str, open_time: str | None, close_time: str | None, is_closed: bool = False) -> None:
        self.initialize_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO operating_hours (day_of_week, open_time, close_time, is_closed)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day_of_week) DO UPDATE SET
                    open_time=excluded.open_time,
                    close_time=excluded.close_time,
                    is_closed=excluded.is_closed
                """,
                (day_of_week, open_time, close_time, int(is_closed)),
            )

    def has_data(self) -> bool:
        return bool(self.get_profile() or self.get_services() or self.get_operating_hours() or self.get_dentists())

    def get_profile(self) -> dict[str, Any]:
        if not self.db_path.exists():
            return {}
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value, verified_at FROM clinic_profile ORDER BY key").fetchall()
            return {r["key"]: {"value": r["value"], "verified_at": r["verified_at"]} for r in rows}

    def get_dentists(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute("SELECT name, qualifications, specialty, schedule FROM dentists ORDER BY name").fetchall()
            return [dict(r) for r in rows]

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

    def build_clinic_context(self) -> str | None:
        """Format verified SQLite records into grounded prompt context (or None if empty)."""
        if not self.has_data():
            return None
        lines: list[str] = ["Verified clinic records:"]
        for key, info in self.get_profile().items():
            lines.append(f"- {key}: {info['value']} (verified {info['verified_at']})")
        for d in self.get_dentists():
            sched = f" | Schedule: {d['schedule']}" if d.get("schedule") else ""
            lines.append(f"- Dentist: {d['name']} ({d['qualifications']}, {d['specialty']}){sched}")
        for s in self.get_services():
            fee = s["fee_display"] or "Not listed"
            lines.append(f"- Service: {s['name']} — {s['description']} | Fee: {fee}")
        for h in self.get_operating_hours():
            hrs = "Closed" if h["is_closed"] else f"{h['open_time']}–{h['close_time']}"
            lines.append(f"- Hours ({h['day_of_week']}): {hrs}")
        return "\n".join(lines)
