"""Post hoc analysis of recorded answers. No model calls, no routing service."""

import json
from decimal import Decimal

from pilot import CASES, HERE, PROTOCOL
from score import score


def accepted_line(case, pair):
    line = pair["code"]
    if line is None or line != pair["test"]:
        return None
    index = line - case["first_line"]
    if 0 <= index < len(case["lines"]) and case["lines"][index].strip():
        return line
    return None


def main():
    paths = [HERE / f"{name}.jsonl" for name in ("gemma12", "gemma31", "qwen27")]
    reports = [score(path) for path in paths]
    tasks = {c["task"] for c in CASES}
    if ([r["model"] for r in reports] != PROTOCOL["models"]
            or any(r["tasks"].keys() != tasks for r in reports)):
        raise ValueError("Expected the three complete recorded models in protocol order.")
    small, large, _ = reports
    accepted, routed, misses = [], [], []
    fallback_hits = 0
    print("Post hoc replay | task: 12B code / test -> choice (reference)")
    for case in CASES:
        task = case["task"]
        pair = small["tasks"][task]
        choice = accepted_line(case, pair)
        if choice is None:
            routed.append(task)
            choice = large["tasks"][task]["code"]
            fallback_hits += choice == case["gold"]
        else:
            accepted.append(task)
            if choice != case["gold"]:
                misses.append(task)
        route = "31B" if task in routed else "12B"
        print(f"{task}: {pair['code']} / {pair['test']} -> {route} {choice} ({case['gold']})")

    n = len(tasks)
    kept = len(accepted) - len(misses)
    code, test = (Decimal(str(small[key]["seconds_total"])) for key in ("code", "test"))
    rows = [json.loads(s, parse_float=Decimal) for s in paths[1].read_text(encoding="utf-8").splitlines()[1:]]
    fallback = sum(r["seconds"] for r in rows if r["task"] in routed and r["condition"] == "code")
    print(f"Accepted {len(accepted)}: {kept} hits, {len(misses)} misses: {', '.join(misses)}")
    print(f"Routed {len(routed)}: {fallback_hits} hits: {', '.join(routed)}")
    print(f"Replay: {kept + fallback_hits}/{n} in {2*n + len(routed)} calls; perfect fallback ceiling: {kept + len(routed)}/{n}")
    print(f"Direct 31B: {large['code']['hits']}/{n} in {n} calls")
    print(f"Serial estimate (loaded request seconds): {code:.3f} + {test:.3f} + {fallback:.3f} = "
          f"{code + test + fallback:.3f} vs {large['code']['seconds_total']:.3f} direct")
    for model in reports:
        example = model["tasks"]["possible_change"]
        print(f"possible_change, {model['model']}: {example['code']} / {example['test']}")


if __name__ == "__main__":
    main()
