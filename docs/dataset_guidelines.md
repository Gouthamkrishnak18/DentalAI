# DentalAI Dataset Guidelines

## Target Scale & Distribution (~5,500 Examples)

| Category | Target |
|---|---:|
| `dental_anatomy_and_terminology` | 400 |
| `dental_conditions` | 900 |
| `symptoms_and_possible_causes` | 900 |
| `dental_treatments` | 900 |
| `oral_hygiene_and_prevention` | 600 |
| `patient_faqs` | 600 |
| `emergency_awareness` | 400 |
| `clinic_information` | 500 |
| `patient_communication` | 300 |
| **Total** | **5,500** |

Start with a small, carefully reviewed pilot dataset (e.g., 100–300 records) to validate the end-to-end training pipeline before scaling to 5,500.

## Treatment Coverage Checklist

Every dental treatment covered (root canal, fillings, extraction, implants, crowns, bridges, braces, clear aligners, scaling & polishing, teeth whitening, dentures, gum treatments, pediatric dental treatments) should include:
1. Definition
2. Indications
3. Procedure overview
4. Expected recovery
5. Aftercare
6. Possible complications
7. Common patient questions

## Source Quality Standards

- Use authoritative sources only: dental textbooks, professional dental associations (e.g., ADA, FDI), government health agencies (e.g., NIDCR, CDC, NHS, WHO), and peer-reviewed literature.
- Record `source` and `source_version` for every record.
- Do **not** blindly scrape websites or treat unverified LLM outputs as clinical truth.

## Mandatory Medical Safety Rules

- Never claim to provide a definitive diagnosis.
- Never prescribe medications, dosages, or antibiotics.
- Never recommend unsafe home remedies (e.g., aspirin directly on gums, bleach, DIY extraction).
- Never discourage professional dental evaluation.
- Escalate breathing/swallowing difficulties, rapidly spreading facial swelling, uncontrolled bleeding, and serious facial trauma to immediate emergency medical care.

## Clinical Review & Leakage Prevention

- All clinical records must transition through `draft` → `needs_clinical_review` → `reviewed_approved` by a qualified dental professional before production training.
- Populate `source_group` so all variants derived from the same document or clinical topic stay in a single split (`train`, `validation`, or `test`).
- Run `scripts/validate_dataset.py` before every training run.
