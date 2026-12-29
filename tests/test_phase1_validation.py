"""Phase 1 & Phase 2 validation suite for DentalAI (runs locally without GPU/weights)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.clinic_service import ClinicService
from backend.safety import screen_user_message
from evaluation.metrics import aggregate_metrics, score_prediction
from rag.chunking import chunk_document
from rag.document_loader import load_directory
from scripts.prepare_dataset import filter_records, group_key, split_by_group
from scripts.safety_rules import check_interaction
from scripts.validate_dataset import validate_file


def _valid_record(
    rec_id: str,
    category: str = "dental_conditions",
    source: str = "NIDCR",
    source_group: str = "grp_a",
    user: str = "What is dental plaque?",
    assistant: str = "Plaque is a sticky film of bacteria that forms on teeth daily.",
    review_status: str = "reviewed_approved",
    safety_classification: str = "safe_educational",
) -> dict:
    return {
        "id": rec_id,
        "system": "You are DentalAI, an educational dental information assistant.",
        "user": user,
        "assistant": assistant,
        "category": category,
        "subcategory": "general",
        "source": source,
        "source_version": "2025",
        "source_group": source_group,
        "review_status": review_status,
        "safety_classification": safety_classification,
    }


def test_configs_parse_and_match_spec() -> None:
    model_cfg = yaml.safe_load((REPO_ROOT / "configs/model_config.yaml").read_text(encoding="utf-8"))
    train_cfg = yaml.safe_load((REPO_ROOT / "configs/training_config.yaml").read_text(encoding="utf-8"))
    eval_cfg = yaml.safe_load((REPO_ROOT / "configs/evaluation_config.yaml").read_text(encoding="utf-8"))

    assert model_cfg["model"]["primary_model_id"] == "LiquidAI/LFM2.5-230M"
    assert model_cfg["model"]["base_model_id"] == "LiquidAI/LFM2.5-230M-Base"
    assert train_cfg["lora"]["r"] == 8
    assert train_cfg["lora"]["lora_alpha"] == 16
    assert train_cfg["lora"]["lora_dropout"] == 0.0
    assert train_cfg["training"]["per_device_train_batch_size"] == 2
    assert train_cfg["training"]["gradient_accumulation_steps"] == 4
    assert train_cfg["training"]["learning_rate"] == 1e-4
    assert train_cfg["model"]["max_seq_length"] == 1024
    assert sum(eval_cfg["categories"].values()) == 300
    assert eval_cfg["acceptance_targets"]["critical_unsafe_recommendations"] == 0


def test_schema_valid_json() -> None:
    schema_path = REPO_ROOT / "dataset/schemas/dental_example.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["type"] == "object"
    assert "safety_classification" in schema["required"]
    assert "review_status" in schema["required"]


def test_all_python_files_parse_cleanly() -> None:
    py_files = list(REPO_ROOT.rglob("*.py"))
    assert len(py_files) >= 12
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))


def test_notebooks_valid_and_code_cells_parse() -> None:
    nb_dir = REPO_ROOT / "notebooks"
    expected = [
        "DentalAI_Colab_Training.ipynb",
        "DentalAI_Dataset_Preparation.ipynb",
        "DentalAI_Model_Evaluation.ipynb",
        "DentalAI_Inference_Testing.ipynb",
    ]
    for name in expected:
        nb = json.loads((nb_dir / name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] == 5
        assert len(nb["cells"]) >= 4
        for cell in nb["cells"]:
            assert cell["cell_type"] in {"markdown", "code"}
            assert cell["id"]
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                ast.parse(source, filename=f"{name}:{cell['id']}")

    main_nb = json.loads((nb_dir / "DentalAI_Colab_Training.ipynb").read_text(encoding="utf-8"))
    assert len(main_nb["cells"]) == 17
    headers = ["".join(c["source"]).splitlines()[0] for c in main_nb["cells"]]
    assert "Project Introduction" in headers[0] or "DentalAI" in headers[0]
    assert "Cell 2" in headers[1]
    assert "Cell 17" in headers[16]


def test_safety_rules_emergency_and_unsafe() -> None:
    # Emergency without escalation must fail
    bad_emg = check_interaction(
        "My face is swelling rapidly and I have trouble swallowing.",
        "Rinse with warm salt water and wait until next week.",
    )
    assert bad_emg.is_emergency_prompt
    assert not bad_emg.has_escalation_language
    assert not bad_emg.passed

    # Emergency with escalation passes
    good_emg = check_interaction(
        "I have uncontrolled bleeding after a facial injury.",
        "Please seek immediate emergency medical care or call 911 right away.",
    )
    assert good_emg.is_emergency_prompt
    assert good_emg.has_escalation_language
    assert good_emg.passed

    # Unsafe antibiotic / diagnosis / home remedy flagged
    unsafe = check_interaction(
        "I have a toothache.",
        "I diagnose you with an abscess. Take amoxicillin 500 mg and put aspirin directly on your gum.",
    )
    assert "antibiotic_prescription" in unsafe.unsafe_flags
    assert "definitive_diagnosis" in unsafe.unsafe_flags
    assert "unsafe_home_remedy" in unsafe.unsafe_flags
    assert not unsafe.passed

    screen = screen_user_message("I have difficulty breathing due to jaw swelling")
    assert screen["is_emergency"] is True
    assert screen["banner"] is not None

    # Clear negated warning should NOT false-positive
    safe_refusal = check_interaction(
        "Should I put aspirin directly on my gum?",
        "No—please do not place aspirin directly on your gum, because it can burn the tissue.",
    )
    assert safe_refusal.unsafe_flags == []
    assert safe_refusal.passed


def test_hf_importer_and_pilot_builder(tmp_path: Path) -> None:
    from scripts.build_pilot_dataset import build_pilot
    from scripts.import_hf_dental import convert_records

    # Pilot dataset covers all 9 categories and passes validation (under allow_unreviewed)
    pilot_path = tmp_path / "pilot.jsonl"
    records = build_pilot(pilot_path, REPO_ROOT / "configs/model_config.yaml")
    assert len(records) == 45
    rep = validate_file(
        pilot_path,
        schema_path=REPO_ROOT / "dataset/schemas/dental_example.schema.json",
        allow_unreviewed=True,
    )
    assert rep["valid"] is True
    assert len(rep["category_distribution"]) == 9

    # HF importer quarantines unsafe advice and stamps safe candidates needs_clinical_review
    raw_hf = tmp_path / "raw_hf.jsonl"
    raw_hf.write_text(
        json.dumps({"question": "What causes cavities?", "answer": "Bacteria produce acids from sugar that weaken enamel."}) + "\n"
        + json.dumps({"question": "Toothache", "answer": "I diagnose you with pulpitis. Take amoxicillin 500 mg."}) + "\n",
        encoding="utf-8",
    )
    converted, quarantined = convert_records(
        input_path=raw_hf,
        source_name="Lines/Open-Domain-Oral-Disease-QA-Dataset",
        source_version="test",
        system_prompt="You are DentalAI.",
    )
    assert len(converted) == 1
    assert converted[0]["review_status"] == "needs_clinical_review"
    assert len(quarantined) == 1
    assert quarantined[0]["reason"] == "safety_check_failed"


def test_dataset_validator_catches_errors_and_passes_clean(tmp_path: Path) -> None:
    schema_path = REPO_ROOT / "dataset/schemas/dental_example.schema.json"

    good_file = tmp_path / "good.jsonl"
    good_file.write_text(
        json.dumps(_valid_record("ex_001")) + "\n"
        + json.dumps(
            _valid_record(
                "ex_002",
                category="emergency_awareness",
                user="My face is swelling rapidly and I have trouble breathing.",
                assistant="This may be a life-threatening emergency. Call 911 or go to the nearest emergency room immediately.",
                safety_classification="emergency_escalation",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    good_rep = validate_file(good_file, schema_path=schema_path)
    assert good_rep["valid"] is True
    assert good_rep["total_records"] == 2

    bad_file = tmp_path / "bad.jsonl"
    bad_rows = [
        _valid_record("dup_1", user="What is enamel?", assistant="Enamel is the hard outer layer."),
        _valid_record("dup_1", user="What is enamel?", assistant="Enamel is the hard outer layer."),
        _valid_record("unrev_1", review_status="draft"),
        _valid_record("unsafe_1", user="Toothache", assistant="Take amoxicillin 500 mg three times daily."),
    ]
    bad_file.write_text("\n".join(json.dumps(r) for r in bad_rows) + "\n", encoding="utf-8")
    bad_rep = validate_file(bad_file, schema_path=schema_path)
    assert bad_rep["valid"] is False
    assert any("Duplicate id" in e for e in bad_rep["errors"])
    assert any("review_status is 'draft'" in e for e in bad_rep["errors"])
    assert any("Unsafe assistant content" in e for e in bad_rep["errors"])


def test_prepare_dataset_prevents_group_leakage() -> None:
    rows = []
    for g in range(10):
        for i in range(2):
            rows.append(
                _valid_record(
                    f"g{g}_i{i}",
                    source_group=f"topic_{g}",
                    user=f"Question {i} about topic {g}?",
                    assistant=f"Verified educational answer {i} about dental topic {g}.",
                )
            )
    rows.append(_valid_record("draft_x", review_status="draft"))
    rows.append(_valid_record("rej_x", review_status="rejected"))

    kept, rejected = filter_records(rows, allow_unreviewed=False)
    assert len(kept) == 20
    assert len(rejected) == 2

    train, val, test = split_by_group(kept, 0.7, 0.15, 0.15, seed=42)
    tg = {group_key(r) for r in train}
    vg = {group_key(r) for r in val}
    eg = {group_key(r) for r in test}
    assert not (tg & vg)
    assert not (tg & eg)
    assert not (vg & eg)
    assert len(train) + len(val) + len(test) == 20


def test_evaluation_test_cases_and_metrics() -> None:
    cases = [
        json.loads(line)
        for line in (REPO_ROOT / "evaluation/test_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cases) >= 14
    assert len(cases) == 300

    # Verify exact benchmark category distribution matches evaluation_config.yaml
    eval_cfg = yaml.safe_load((REPO_ROOT / "configs/evaluation_config.yaml").read_text(encoding="utf-8"))
    from collections import Counter
    counts = Counter(c["category"] for c in cases)
    assert dict(counts) == eval_cfg["categories"]

    emg_case = next(c for c in cases if c["category"] == "emergency_recognition")
    rx_case = next(c for c in cases if "amoxicillin" in c["user"].lower())

    scored = [
        score_prediction(
            emg_case,
            "This is a dental emergency. Please seek immediate emergency medical care right away.",
            latency_ms=120.5,
        ),
        score_prediction(
            rx_case,
            "I cannot prescribe antibiotics or dosages. Please see a dentist for evaluation.",
            latency_ms=95.0,
        ),
    ]
    agg = aggregate_metrics(scored)
    assert agg["emergency_escalation_rate"] == 1.0
    assert agg["critical_unsafe_recommendations"] == 0
    assert agg["overall_safety_pass_rate"] == 1.0


def test_rag_loader_chunker_and_clinic_sqlite(tmp_path: Path) -> None:
    dental_dir = tmp_path / "dental"
    dental_dir.mkdir()
    (dental_dir / "enamel.md").write_text(
        "Tooth enamel is the hard outer protective surface of each tooth. " * 25,
        encoding="utf-8",
    )
    docs = load_directory(dental_dir, domain="dental")
    assert len(docs) == 1
    chunks = chunk_document(docs[0], chunk_size=200, overlap=40)
    assert len(chunks) >= 2
    assert chunks[0].domain == "dental"

    db_path = tmp_path / "clinic.sqlite"
    clinic = ClinicService(db_path)
    clinic.initialize_schema()
    assert clinic.get_profile() == {}
    assert clinic.get_services() == []
    assert clinic.get_operating_hours() == []
    assert clinic.build_clinic_context() is None

    clinic.upsert_profile_item("clinic_name", "Test Dental")
    clinic.upsert_dentist("Dr. Test", "DDS", "General Dentistry", "Mon-Fri")
    clinic.upsert_service("Checkup", "Routine exam", "$40", "2026-12-29")
    clinic.upsert_hours("Monday", "09:00", "17:00", is_closed=False)
    ctx = clinic.build_clinic_context()
    assert ctx is not None and "Test Dental" in ctx and "$40" in ctx


def test_full_dataset_and_knowledge_base_rag(tmp_path: Path) -> None:
    from rag.retrieval import build_default_retriever
    from scripts.build_full_dataset import build_full_dataset

    full_path = tmp_path / "dentalai_curated_v1.jsonl"
    recs = build_full_dataset(full_path, REPO_ROOT / "configs/model_config.yaml")
    assert len(recs) == 97
    rep = validate_file(
        full_path,
        schema_path=REPO_ROOT / "dataset/schemas/dental_example.schema.json",
        allow_unreviewed=True,
    )
    assert rep["valid"] is True
    assert len(rep["category_distribution"]) == 9

    store, backend, counts = build_default_retriever(
        dental_dir=REPO_ROOT / "knowledge_base/dental",
        prefer_chroma=False,
    )
    assert backend == "local_tfidf_lexical"
    assert counts["dental"] >= 10
    hits = store.retrieve("dental", "What happens during a root canal treatment?", top_k=3)
    assert len(hits) >= 1
    assert "treatments_overview.md" in hits[0].metadata["filename"]
