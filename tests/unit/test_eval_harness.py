import json

from eval.answer_wer import latest_report_with_generation
from eval.run_eval import ann_check, safe_call


def test_ann_check_with_no_rows_does_not_crash(make_pipeline):
    out = ann_check(make_pipeline(), [])
    assert out["n_queries"] == 0 and out["min_overlap"] is None and out["mean_overlap_with_exact"] is None


def test_ann_check_with_rows_reports_overlap(make_pipeline):
    out = ann_check(make_pipeline(), [{"question": "contraindications of warfarin"}])
    assert out["n_queries"] == 1 and 0.0 <= out["min_overlap"] <= 1.0


def test_safe_call_returns_result_or_error_dict():
    assert safe_call(lambda: {"a": 1}) == {"a": 1}
    out = safe_call(lambda: (_ for _ in ()).throw(ValueError("boom")))
    assert out == {"error": "ValueError: boom"}


def test_latest_report_with_generation_skips_reports_without_it(tmp_path):
    assert latest_report_with_generation(tmp_path) is None
    (tmp_path / "eval_20250101_000000.json").write_text(json.dumps({"generation": {"wer_by_category": {"a": 0.1}}}))
    (tmp_path / "eval_20250102_000000.json").write_text(json.dumps({"systems": {}}))
    assert latest_report_with_generation(tmp_path).name == "eval_20250101_000000.json"
