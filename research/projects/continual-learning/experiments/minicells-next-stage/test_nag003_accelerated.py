import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import torch

import kaggle_nag003_accelerated as launcher
import nag003_accelerated as exp
from nag003_fast_fixture import KINDS, panels
from test_multicell_developer_mvp import open_fixture


class AcceleratedTest(unittest.TestCase):
    def test_fixture_coverage_and_worker_isolation(self):
        fast, restart = panels("fast")
        full, full_restart = panels("full")
        self.assertEqual(len(fast), 32)
        self.assertEqual(len(full), 84)
        self.assertEqual(len(full_restart), 24)
        self.assertEqual(len(restart), 8)
        for kind in KINDS:
            self.assertEqual(sum(row["kind"] == kind for row in fast), 8)
            self.assertEqual(sum(row["id"] in restart and row["kind"] == kind for row in fast), 2)
        self.assertFalse({x["id"] for x in fast} & {x["id"] for x in full})
        a, b = exp.schedule(fast, restart)
        self.assertEqual([len(a), len(b)], [16, 16])
        self.assertEqual([sum(row["id"] in restart for row in part) for part in (a, b)], [4, 4])

    def test_eos_at_96_and_later_answer(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return "Ruby" if 7 in ids else "I cannot tell"

        case = dict(question="Which language?", gold="Ruby", candidates=["Ruby", "Java", "Go", "Python"])
        at_96 = exp.slice_96(Tokenizer(), dict(token_ids=[3] * 94 + [7, 2], eos_token_id=2), case)
        self.assertTrue(at_96["eos"] and at_96["generation"]["complete_and_stopped"])
        after = exp.slice_96(Tokenizer(), dict(token_ids=[3] * 96 + [7, 2], eos_token_id=2), case)
        self.assertFalse(after["eos"] or after["generation"]["extraction_correct"])
        self.assertEqual(after["termination_reason"], "MAX_TOKEN_LIMIT_REACHED")

    def test_native_baseline_preflight_and_uncalibrated_selector(self):
        case = dict(id="one", group="one", text="Ada writes blue.", question="What did Ada write?",
                    candidates=["blue", "red", "green", "white"], gold="blue")
        budgets = []
        original = exp.trace_generation

        def traced(runtime, question, kwargs, budget):
            budgets.append(budget)
            return original(runtime, question, kwargs, budget)

        with TemporaryDirectory() as tmp, open_fixture(Path(tmp), max_cells=1) as runtime:
            eos = runtime._backbone.tokenizer.eos_token_id
            def head(hidden):
                logits = torch.zeros((*hidden.shape[:-1], 32), dtype=hidden.dtype)
                logits[..., eos] = 9
                return logits
            with patch.object(runtime._backbone.model, "lm_head", head), patch.object(exp, "trace_generation", traced):
                restore = Path(tmp) / "frozen.cell"
                row = exp.run_case(runtime, case, False, verify=True, save=restore)
                loaded = exp.run_case(runtime, case, False, restore=restore)
            self.assertEqual(runtime.list_cells(), [])
        self.assertEqual(set(row["lanes"]), set(exp.ACTIVE[:3]))
        self.assertEqual(row["auto_status"], exp.AUTO_DISABLED)
        self.assertEqual(row["state"]["state_hash"], loaded["state"]["state_hash"])
        self.assertEqual(budgets, [96, 96, 96])
        for lane in row["lanes"].values():
            self.assertEqual(lane["budget"], 192)
            self.assertEqual(lane["prefix_96"]["token_ids"], [eos])
            self.assertTrue(lane["independent_96"]["token_match"])

    def test_worker_processes_receive_distinct_visible_devices(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = root / launcher.ENGINE
            engine.write_text("import os; print(os.environ['CUDA_VISIBLE_DEVICES'])")
            launcher.run_phase(root, root, root, root, root / "identity.json", ["GPU-A", "GPU-B"],
                               "fast", "a", time.monotonic() + 20)
            self.assertEqual((root / "worker-0-a.log").read_text().strip(), "GPU-A")
            self.assertEqual((root / "worker-1-a.log").read_text().strip(), "GPU-B")
