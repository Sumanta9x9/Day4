import pytest

from ragmed.retrieval.fusion import rrf


def test_rrf_matches_hand_computed_scores():
    out = dict(rrf([["a", "b", "c"], ["b", "a", "d"]], [1.0, 1.0], k=60))
    assert out["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["c"] == pytest.approx(1 / 63)
    assert out["d"] == pytest.approx(1 / 63)


def test_weights_change_order():
    lists = [["a", "b"], ["b", "a"]]
    assert rrf(lists, [2.0, 1.0])[0][0] == "a"
    assert rrf(lists, [1.0, 2.0])[0][0] == "b"


def test_item_in_only_one_list_still_appears_and_order_is_descending():
    out = rrf([["x", "y"], ["z"]], [1.0, 1.0])
    ids = [i for i, _ in out]
    assert set(ids) == {"x", "y", "z"}
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True)


def test_empty_inputs():
    assert rrf([], []) == []
    assert rrf([[], []], [1.0, 1.0]) == []
