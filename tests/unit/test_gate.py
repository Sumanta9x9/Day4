import threading
import time

from ragmed.concurrency import GatedEmbedder, GatedReranker, InferenceGate


class Probe:
    def __init__(self):
        self.now = self.peak = 0
        self.lock = threading.Lock()

    def work(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
        time.sleep(0.03)
        with self.lock:
            self.now -= 1


def test_gate_limits_concurrent_inference_and_returns_all_results():
    probe = Probe()

    class Inner:
        def rerank(self, q, chunks, top_n):
            probe.work()
            return [(q, 1.0)]

    g = GatedReranker(Inner(), InferenceGate(2))
    out = []
    ts = [threading.Thread(target=lambda i=i: out.append(g.rerank(f"q{i}", [], 1))) for i in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert probe.peak <= 2 and len(out) == 8


def test_gated_embedder_passes_through_attributes_and_both_methods():
    class Inner:
        model_name = "m"
        def embed_query(self, t): return [1.0]
        def embed_documents(self, ts): return [[1.0]] * len(ts)
        def count_tokens(self, t): return 3

    g = GatedEmbedder(Inner(), InferenceGate(1))
    assert g.embed_query("x") == [1.0] and g.embed_documents(["a", "b"]) == [[1.0], [1.0]]
    assert g.model_name == "m" and g.count_tokens("x") == 3
