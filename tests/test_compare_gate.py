"""Regression checks for pairing the gate results by the frozen 50 IDs."""

from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.eval.compare_gate import BASELINE_CONFIG, DEFAULT_GATE_CONFIG, DEFAULT_LABELS, compare_runs
from src.eval.run_config import ROOT, load_run
from src.eval.run_output import RunOutput, open_checkpoint


class GateTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.baseline = RunOutput(load_run(BASELINE_CONFIG), ROOT / "results")
        self.candidate = RunOutput(load_run(DEFAULT_GATE_CONFIG), Path(work.name))
        self.labels = json.loads(DEFAULT_LABELS.read_text(encoding="utf-8"))

    def test_baseline_uses_the_paired_subset(self):
        report = compare_runs(self.baseline, self.candidate, self.labels, baseline_only=True)
        self.assertIn("| Overall | 50 | 61.86% | Pending |", report)
        self.assertNotIn("Gate outcome", report)

    def populate_candidate(self, *, change_gold=False):
        baseline = {row["qid"]: row for row in self.baseline.read_complete()}
        with closing(open_checkpoint(self.candidate.checkpoint)) as database:
            for qid in self.candidate.run.question_ids:
                result = dict(
                    baseline[qid], exp_id=self.candidate.exp_id, system="B3",
                    config_hash=self.candidate.run.config_hash,
                )
                if change_gold and qid == self.candidate.run.question_ids[0]:
                    result.update(gold=["fixture replacement"], pred="", anls=0.0, abstained=False)
                self.candidate.save(database, result, {"qid": qid, "calls": []})
            self.candidate.publish(database)

    def test_exact_tie_does_not_pass_the_gate(self):
        self.populate_candidate()
        report = compare_runs(self.baseline, self.candidate, self.labels)
        self.assertIn("| Overall | 50 | 61.86% | 61.86% | +0.00 |", report)
        self.assertIn("B3 did not beat B1", report)

    def test_mismatched_gold_is_rejected(self):
        self.populate_candidate(change_gold=True)
        with self.assertRaisesRegex(ValueError, "gold answer differs"):
            compare_runs(self.baseline, self.candidate, self.labels)


if __name__ == "__main__":
    unittest.main()
