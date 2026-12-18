"""Lightweight checks. Neither the original functions nor an LLM run here."""

import json
import tempfile
import unittest
from pathlib import Path

from pilot import CASES, HERE, guess, plan, prompt
from score import score


class PilotTests(unittest.TestCase):
    def test_paired_prompts(self):
        jobs = list(plan())
        self.assertEqual(len(jobs), 2 * len(CASES))
        for i, case in enumerate(CASES):
            pair = list(plan(case["task"]))
            self.assertEqual(pair, jobs[i * 2:i * 2 + 2])
            self.assertEqual([p[1] for p in pair], ["test", "code"] if i % 2 else ["code", "test"])
            before = prompt(case, "code")
            after = prompt(case, "test")
            self.assertEqual(before, after.split("\n\nFailing test (JSON):\n")[0])
            self.assertNotIn("Traceback", after)
            self.assertNotIn("gold", after)
            self.assertIn(f"{case['first_line']}: def {case['task']}(", before)
            self.assertTrue(any(line.startswith(f"{case['gold']}: ") for line in before.splitlines()))

    def test_strict_numeric_output(self):
        for answer, finish, expected in [
            ("10\n", "stop", 10), (" 08", "stop", 8), ("8 or 10", "stop", None),
            ("2", "length", None), ("", "error", None), ("10000", "stop", None),
            ("Line 7", "stop", None), ("-1", "stop", None),
        ]:
            self.assertEqual(guess({"raw": answer, "finish": finish}), expected)

    def test_rescore_original_pair_and_reject_corruption(self):
        rows = [json.loads(r) for r in (HERE / "gemma12.jsonl").read_text(encoding="utf-8").splitlines()]
        rows[0]["meta"]["one_case"] = "get_factors"
        pair = [rows[0], *(r for r in rows[1:] if r["task"] == "get_factors")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.jsonl"
            def store(items):
                path.write_text("\n".join(map(json.dumps, items)), encoding="utf-8")
            store(pair)
            self.assertEqual(score(path)["test"]["n"], 1)
            for changed in [pair[:-1], [pair[0], pair[2], pair[1]],
                            [*pair[:2], pair[2] | {"correct": not pair[2]["correct"]}],
                            [*pair[:2], pair[2] | {"cached_tokens": 1}]]:
                store(changed)
                with self.assertRaises(ValueError):
                    score(path)


if __name__ == "__main__":
    unittest.main()
