from ragmed.observability import Metrics


def test_snapshot_includes_time_to_evidence_and_tokens_per_second():
    m = Metrics()
    for tte, tps in [(100.0, 40.0), (300.0, 60.0), (200.0, None)]:
        m.record(total_ms=1000.0, ttft_ms=500.0, abstain=False, emergency=False, tte_ms=tte, tokens_per_s=tps)
    s = m.snapshot()
    assert s["tte_ms"]["p50"] == 200.0 and s["tte_ms"]["p95"] > 200.0
    assert s["tokens_per_s"] == 50.0 and s["requests"] == 3


def test_snapshot_with_no_data_has_none_values():
    s = Metrics().snapshot()
    assert s["tte_ms"] == {"p50": None, "p95": None} and s["tokens_per_s"] is None
