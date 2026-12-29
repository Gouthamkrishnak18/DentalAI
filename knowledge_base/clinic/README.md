# Verified Clinic Knowledge Base

Do **not** commit real private clinic records, staff PII, or patient-identifiable data to GitHub.

Store clinic-specific JSON/CSV/SQLite files locally (they are excluded by `.gitignore`) and load structured exact facts (hours, fees, dentist profiles, payment/insurance, emergency contact) via `backend/clinic_service.py`.

When clinic information is unavailable or unverified, DentalAI must explicitly state that it cannot be verified rather than guessing.
