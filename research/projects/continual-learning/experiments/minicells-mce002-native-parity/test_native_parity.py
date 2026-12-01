"""CPU tests for continuous cache, matched tokens, EOS, and aggregation."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from native_parity import BUDGET, native, collect


class Cache:
    def __init__(self):
        self.ids = []

    def get_seq_length(self):
        return len(self.ids)

    def to_legacy_cache(self):
        return [dict(recurrent_state=(True,), conv_state=(True,))] if self.ids else []


class Backbone:
    def __init__(self, answer):
        self.tokenizer = SimpleNamespace(eos_token_id=0, encode=lambda text, **_: list(map(ord, text)),
                                         decode=lambda tokens, **_: str(tokens))
        self.model = SimpleNamespace(lm_head=lambda hidden: hidden)
        self.answer = iter(answer)
        self.calls = []
        self.prompt_done = False
        self.cache = None

    def stream(self, state):
        self.cache = Cache()
        return self.cache

    def step(self, ids, caches, weights):
        assert caches == [self.cache] and weights == [1.0]
        self.calls.append(list(ids))
        self.cache.ids.extend(ids)
        if list(map(ord, "\nAnswer:")) == self.cache.ids[-8:]:
            self.prompt_done = True
        token = next(self.answer) if self.prompt_done else 1
        return torch.tensor([[[1., 0.] if token == 0 else [0., 1.]]])


class NativeParityTest(unittest.TestCase):
    def test_native_full_context_preserves_the_working_cache_and_stops(self):
        model = Backbone([1, 0])
        prefix = [65] * 35
        result = native(model, "Query", prefix, 32)
        self.assertEqual(model.calls, [[65] * 32, [65] * 3, list(map(ord, "Query")),
                                       list(map(ord, "\nAnswer:")), [1]])
        self.assertEqual(result["query_boundary"], {"cursor": 35, "conv_layers": 1, "recurrent_layers": 1})
        self.assertEqual(result["output_token_ids"], [1, 0])
        self.assertEqual((result["text"], result["finish_reason"]), ("[1]", "eos"))

    def test_empty_native_context_stops_at_budget(self):
        result = native(Backbone([1] * BUDGET), "Query", [], 32)
        self.assertEqual(result["query_boundary"], {"cursor": 0, "conv_layers": 0, "recurrent_layers": 0})
        self.assertEqual(result["input_token_ids"], list(map(ord, "Query\nAnswer:")))
        self.assertEqual((len(result["output_token_ids"]), result["finish_reason"]), (BUDGET, "length"))

    def test_collect_keeps_incomplete_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            complete, metrics = collect(out)
            self.assertFalse(complete)
            self.assertEqual(set(metrics), {"native_base", "native_full_context", "single_cell"})
            self.assertTrue((out / "review-template.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
