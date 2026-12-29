# DentalAI Dataset Directory

## Target Distribution (~5,500 Examples)

| Category key | Display name | Target |
|---|---|---:|
| `dental_anatomy_and_terminology` | Dental anatomy and terminology | 400 |
| `dental_conditions` | Dental conditions | 900 |
| `symptoms_and_possible_causes` | Symptoms and possible causes | 900 |
| `dental_treatments` | Dental treatments | 900 |
| `oral_hygiene_and_prevention` | Oral hygiene and prevention | 600 |
| `patient_faqs` | Patient FAQs | 600 |
| `emergency_awareness` | Emergency awareness | 400 |
| `clinic_information` | Clinic information (template/grounding examples) | 500 |
| `patient_communication` | Patient communication | 300 |
| **Total** | | **5,500** |

## Directory Layout

- `schemas/dental_example.schema.json` — JSON Schema for all SFT records.
- `raw/` — Local raw source extracts (gitignored).
- `processed/` — Generated `train.jsonl`, `validation.jsonl`, `test.jsonl` (gitignored; store versioned datasets on Google Drive).
- `evaluation/` — Holdout evaluation artifacts.

## Leakage Prevention

Use `scripts/prepare_dataset.py` to split data by `source_group` (falling back to normalized `source` + `subcategory`) so related question variants and source documents never cross `train`, `validation`, and `test`.

## Safety & Clinical Review Policy

- Unreviewed (`draft`, `needs_clinical_review`), `rejected`, or `unsafe_do_not_train` records are **excluded by default** from training exports.
- All clinical records must be reviewed by a qualified dental professional before production fine-tuning.
- Never commit patient-identifiable data or private clinic records to GitHub.
