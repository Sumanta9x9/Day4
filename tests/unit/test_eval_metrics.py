import math

import pytest

from eval.metrics import hit_rate, mrr, ndcg_at_k, precision_at_k, recall_at_k, unique_anchors, wer
from ragmed.schemas import Chunk

RANKED = ["a", "b", "c", "d"]
REL = {"b", "d"}


def test_recall_precision_hit_mrr_hand_computed():
    assert recall_at_k(RANKED, REL, 2) == 0.5 and recall_at_k(RANKED, REL, 4) == 1.0
    assert precision_at_k(RANKED, REL, 2) == 0.5 and precision_at_k(RANKED, REL, 4) == 0.5
    assert mrr(RANKED, REL) == 0.5 and mrr(["x", "y"], REL) == 0.0
    assert hit_rate(RANKED, REL, 1) == 0.0 and hit_rate(RANKED, REL, 2) == 1.0


def test_ndcg_binary_hand_computed():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, REL, 4) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["b", "d", "a"], REL, 3) == pytest.approx(1.0)


def test_mrr_cutoff_and_empty_relevant_is_none():
    assert mrr(["x"] * 10 + ["b"], REL, k=10) == 0.0
    assert recall_at_k(RANKED, set(), 3) is None and ndcg_at_k(RANKED, set(), 3) is None


def test_unique_anchors_preserve_order_and_dedupe():
    cs = [Chunk(chunk_id=str(i), doc_id="D", text="t", source_file="f.md", section_path=s)
          for i, s in enumerate(["3 A", "3 A", "4 B", "3 A"])]
    assert unique_anchors(cs) == ["f.md#3 A", "f.md#4 B"]


def test_wer_normalises_and_scores():
    assert wer("The cat, sat.", "the cat sat") == 0.0
    assert wer("a b c", "x y z") == 1.0
    assert wer("the cat sat", "the cat") == pytest.approx(1 / 3)
    assert wer("", "") == 0.0 and wer("", "something") == 1.0
