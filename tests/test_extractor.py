import json

import pytest
from fastapi.testclient import TestClient

from extractor import prompts, report
from extractor.api import app, get_provider
from extractor.parsing import extract_json_text, parse
from extractor.providers import MockProvider
from extractor.runner import load_docs, run_grid
from extractor.scoring import score_doc, skills_f1, text_match

GOLD = {
    "title": "Backend Engineer", "company": "Acme", "location": None, "work_mode": "remote",
    "employment_type": None, "experience_min_years": 2, "experience_max_years": None,
    "salary_min": 1200000, "salary_max": None, "salary_currency": "INR", "salary_period": "year",
    "skills": ["Python", "PostgreSQL"], "apply_email": None,
}


# ---------- parsing ----------
def test_strips_markdown_fence_and_chatter():
    raw = 'Sure! Here it is:\n```json\n{"title": "X", "skills": []}\n```'
    assert json.loads(extract_json_text(raw)) == {"title": "X", "skills": []}


def test_parse_flags_invalid_json():
    r = parse("{not json")
    assert not r.json_valid and not r.schema_valid and r.data is None


def test_parse_flags_schema_errors_but_keeps_data():
    r = parse(json.dumps({"title": "X", "work_mode": "sometimes"}))
    assert r.json_valid and not r.schema_valid and "work_mode" in r.error
    assert r.data["title"] == "X"


def test_parse_rejects_unknown_fields():
    assert not parse(json.dumps({"title": "X", "bonus": True})).schema_valid


# ---------- scoring ----------
def test_text_match_allows_subset_titles():
    assert text_match("Software Engineer", "Engineer") == 1.0
    assert text_match("Data Scientist", "Backend Engineer") == 0.0


def test_skills_f1_normalises_aliases():
    assert skills_f1(["postgres", "python"], ["PostgreSQL", "Python"]) == 1.0
    assert skills_f1(["Python"], ["Python", "Go"]) == pytest.approx(2 / 3)
    assert skills_f1([], []) == 1.0


def test_perfect_prediction_scores_one():
    s = score_doc(dict(GOLD), GOLD)
    assert s.accuracy == 1.0 and s.hallucinated == [] and s.missed == []


def test_hallucination_and_miss_are_tracked():
    pred = dict(GOLD, location="Bengaluru", employment_type="full_time", company=None)
    s = score_doc(pred, GOLD)
    assert set(s.hallucinated) == {"location", "employment_type"}
    assert s.missed == ["company"]
    assert s.accuracy == pytest.approx(10 / 13)


def test_salary_tolerance_is_one_percent():
    assert score_doc(dict(GOLD, salary_min=1205000), GOLD).field_scores["salary_min"] == 1.0
    assert score_doc(dict(GOLD, salary_min=12), GOLD).field_scores["salary_min"] == 0.0


def test_unparseable_output_scores_zero():
    assert score_doc(None, GOLD).accuracy == 0.0


# ---------- prompts ----------
def test_prompt_variants_differ_and_include_posting():
    built = {v: prompts.build(v, "POSTING-XYZ") for v in prompts.VARIANTS}
    assert all("POSTING-XYZ" in p.user for p in built.values())
    assert "Example 1" not in built["zero_shot"].system
    assert "Example 1" in built["few_shot"].system
    assert "Never guess" in built["few_shot_guarded"].system


def test_few_shot_examples_match_schema():
    for _, out in prompts.EXAMPLES:
        assert parse(json.dumps(out)).schema_valid


def test_dataset_gold_labels_are_schema_valid():
    docs = load_docs("data/job_posts.jsonl")
    assert len(docs) == 20 and len({d["id"] for d in docs}) == 20
    for d in docs:
        assert parse(json.dumps(d["gold"])).schema_valid, d["id"]


# ---------- end to end (offline) ----------
def _oracle(docs):
    """A mock model that answers with the gold label for whichever posting it sees."""
    by_text = {d["text"]: d["gold"] for d in docs}

    def respond(system, user):
        for text, gold in by_text.items():
            if text in user:
                return "```json\n" + json.dumps(gold) + "\n```"
        return "{}"

    return MockProvider(respond, model="oracle")


def test_run_grid_and_report(tmp_path):
    docs = load_docs("data/job_posts.jsonl")[:3]
    run_dir = tmp_path / "run"
    recs = run_grid([_oracle(docs), MockProvider(lambda s, u: "not json", model="broken")],
                    ["zero_shot"], docs, run_dir / "raw.jsonl")
    assert len(recs) == 6
    md = report.build(run_dir).read_text(encoding="utf-8")
    rows = {r["model"]: r for r in json.loads((run_dir / "summary.json").read_text())}
    assert rows["mock:oracle"]["accuracy"] == 1.0 and rows["mock:oracle"]["json_valid"] == 1.0
    assert rows["mock:broken"]["json_valid"] == 0.0 and rows["mock:broken"]["accuracy"] == 0.0
    assert "| mock:oracle | zero_shot |" in md and (run_dir / "chart.png").exists()


# ---------- API ----------
def test_api_extract_returns_validated_json():
    app.dependency_overrides[get_provider] = lambda: MockProvider(lambda s, u: json.dumps(GOLD))
    try:
        r = TestClient(app).post("/extract", json={"text": "Backend Engineer at Acme, remote, 2+ years"})
        assert r.status_code == 200
        assert r.json()["data"]["company"] == "Acme"
    finally:
        app.dependency_overrides.clear()


def test_api_returns_502_on_bad_model_output():
    app.dependency_overrides[get_provider] = lambda: MockProvider(lambda s, u: "I can't help with that")
    try:
        r = TestClient(app).post("/extract", json={"text": "Backend Engineer at Acme, remote, 2+ years"})
        assert r.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_api_rejects_short_input():
    assert TestClient(app).post("/extract", json={"text": "hi"}).status_code == 422


def test_api_errors_are_excluded_from_quality_metrics():
    base = {"prompt": "zero_shot", "json_valid": True, "schema_valid": True, "field_scores": {f: 1.0 for f in GOLD},
            "hallucinated": [], "missed": [], "empty_gold_fields": 4, "latency_s": 1.0, "input_tokens": 10,
            "output_tokens": 5, "cost_usd": None, "error": None, "raw": "", "pred": None}
    recs = [dict(base, model="m", doc_id="a", ok=True, accuracy=1.0),
            dict(base, model="m", doc_id="b", ok=False, accuracy=0.0, json_valid=False, schema_valid=False,
                 latency_s=None, error="429 RESOURCE_EXHAUSTED")]
    (row,) = report.summarize(recs)
    assert row["n"] == 1 and row["errors"] == 1 and row["accuracy"] == 1.0
