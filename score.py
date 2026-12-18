"""Rescore saved responses against the frozen ground truth without loading a model."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from pilot import CASE_FILE, HERE, PROTOCOL, guess, plan, prompt, sha


def score(path):
    meta, *rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    meta = meta["meta"]
    if meta["protocol_sha256"] != sha(HERE / "protocol.json") or sha(CASE_FILE) != PROTOCOL["case_file_sha256"]:
        raise ValueError(f"{path.name}: protocol or dataset mismatch")
    expected = list(plan(meta["one_case"]))
    if not expected or len(rows) != len(expected):
        raise ValueError(f"{path.name}: incomplete or unexpected number of trials")
    by_task = {}
    for (case, condition), row in zip(expected, rows, strict=True):
        digest = hashlib.sha256(prompt(case, condition).encode()).hexdigest()
        if (row["task"], row["condition"], row["prompt_sha256"]) != (case["task"], condition, digest):
            raise ValueError(f"{path.name}: task order, condition or prompt mismatch at {case['task']}")
        prediction = guess(row)
        correct = prediction == case["gold"]
        if row["prediction"] != prediction or row["correct"] != correct:
            raise ValueError(f"{path.name}: saved score does not match raw output")
        if row.get("cached_tokens") not in (None, 0):
            raise ValueError(f"{path.name}: unexpected prompt cache hit")
        by_task.setdefault(row["task"], {"gold": case["gold"]})[condition] = prediction
    stats = {}
    for condition in ["code", "test"]:
        selected = [r for r in rows if r["condition"] == condition]
        n = len(selected)
        correct = sum(t[condition] == t["gold"] for t in by_task.values())
        stats[condition] = {
            "n": n, "hits": correct, "percent": round(100 * correct / n, 2),
            "input_tokens": sum(r.get("input_tokens", 0) for r in selected),
            "output_tokens": sum(r.get("output_tokens", 0) for r in selected),
            "seconds_total": round(sum(r["seconds"] for r in selected), 3),
            "seconds_median": round(statistics.median(r["seconds"] for r in selected), 3),
            "incomplete": [r["task"] for r in selected if r["finish"] != "stop"],
            "unparseable": [r["task"] for r in selected if guess(r) is None],
        }
    gained = [name for name, t in by_task.items() if t["code"] != t["gold"] == t["test"]]
    lost = [name for name, t in by_task.items() if t["code"] == t["gold"] != t["test"]]
    peak = max((r["peak_working_set_bytes"] for r in rows if r["peak_working_set_bytes"] is not None), default=None)
    return {"model": meta["model"], "weight_bytes": meta["weight_bytes"], "peak_working_set_bytes": peak,
            "load_seconds": meta["load_seconds"], **stats, "gains": gained, "losses": lost,
            "lift_pp": round(100 * (len(gained) - len(lost)) / len(by_task), 2), "tasks": by_task}


def compare(reports):
    result = {"models": reports}
    if [r["model"] for r in reports] == PROTOCOL["models"]:
        small, *others = reports
        if not all(small["tasks"].keys() == other["tasks"].keys() for other in others):
            raise ValueError("Cross-model comparisons require identical task sets")
        result["gemma12_test_minus_other_hits"] = {
            other["model"]: {key: small["test"]["hits"] - other[key]["hits"] for key in ("code", "test")}
            for other in others
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="Default: three bundled reports")
    parser.add_argument("--json", type=Path, help="Write a machine-readable comparison")
    args = parser.parse_args()
    paths = args.files or [HERE / f"{n}.jsonl" for n in ("gemma12", "gemma31", "qwen27")]
    report = compare([score(path) for path in paths])
    for r in report["models"]:
        print(f"{r['model']}: code {r['code']['hits']}/{r['code']['n']} | "
              f"test {r['test']['hits']}/{r['test']['n']} | {r['lift_pp']:+.2f} pp")
        print("  gained:", ", ".join(r["gains"]) or "none", "| lost:", ", ".join(r["losses"]) or "none")
    if args.json:
        if args.json.resolve() in {p.resolve() for p in paths}:
            parser.error("Use a distinct summary file.")
        args.json.write_bytes((json.dumps(report, indent=2) + "\n").encode())
