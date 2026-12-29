"""Opt-in CLI to seed a FICTIONAL local demo clinic SQLite DB for testing Phase 11–13."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.clinic_service import ClinicService


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed fictional demo clinic DB (local only, gitignored).")
    parser.add_argument("--db", type=Path, default=Path("knowledge_base/clinic/clinic.sqlite"))
    args = parser.parse_args()

    svc = ClinicService(args.db)
    svc.upsert_profile_item("clinic_name", "Demo Smile Dental Clinic (Fictional Example)")
    svc.upsert_profile_item("address", "123 Example Street, Demo City (replace with real address)")
    svc.upsert_profile_item("phone", "555-0100 (demo placeholder)")
    svc.upsert_profile_item("emergency_contact", "Call local emergency services (e.g., 911) for urgent emergencies")
    svc.upsert_profile_item("payment_methods", "Cash, Debit/Credit Card (demo placeholder)")
    svc.upsert_profile_item("insurance", "Please verify coverage with clinic reception (demo placeholder)")

    svc.upsert_dentist("Dr. Example One", "BDS / DDS (Demo)", "General Dentistry", "Mon–Fri")
    svc.upsert_service("Routine Consultation", "Oral examination and treatment planning.", "$50 (demo)", "2026-12-29")
    svc.upsert_service("Scaling & Polishing", "Professional plaque and tartar removal.", "$90 (demo)", "2026-12-29")

    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        svc.upsert_hours(day, "09:00", "17:00", is_closed=False)
    svc.upsert_hours("Saturday", "09:00", "13:00", is_closed=False)
    svc.upsert_hours("Sunday", None, None, is_closed=True)

    print(f"Seeded fictional demo clinic database at {args.db} (gitignored).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
