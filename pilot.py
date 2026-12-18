"""Local, paired, single-line localization. Python 3.11+, no pip dependencies."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:18462"
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
CASE_FILE = HERE / "cases.json"
CASES = json.loads(CASE_FILE.read_bytes())["cases"]
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prompt(case, condition):
    code = "\n".join(f"{i}: {line}" for i, line in enumerate(case["lines"], case["first_line"]))
    text = PROTOCOL["prompt"].format(code=code)
    if condition == "test":
        actual = case["actual"]
        values = {"args": case["args"], "expected": case["expected"],
                  "actual": actual["value"] if "value" in actual else actual}
        text += PROTOCOL["suffix"].format(**{k: json.dumps(v, separators=(",", ":")) for k, v in values.items()})
    return text


def guess(row):
    text = row.get("raw", "").strip()
    if row.get("finish") == "stop" and re.fullmatch("[0-9]{1,4}", text):
        return int(text)
    return None


def plan(one=None):
    for i, case in enumerate(CASES):
        if one is None or one == case["task"]:
            for condition in (("test", "code") if i % 2 else ("code", "test")):
                yield case, condition


def read_memory(proc):
    if sys.platform == "win32":
        from ctypes import wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("size", w.DWORD), ("faults", w.DWORD), ("peak", ctypes.c_size_t),
                        ("working", ctypes.c_size_t), ("other", ctypes.c_size_t * 6)]

        stats = Counters()
        stats.size = ctypes.sizeof(stats)
        if ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(int(proc._handle)), ctypes.byref(stats), stats.size):
            return stats.peak
    return None


def check_headroom(size):
    if sys.platform == "win32":
        # MEMORYSTATUSEX: length, load, total physical, available physical, ...
        stats = (ctypes.c_uint64 * 8)()
        stats[0] = ctypes.sizeof(stats)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stats)):
            raise ctypes.WinError()
        if stats[2] < size + 3 * 2**30:
            raise SystemExit("Not enough free physical memory for these weights plus a 3 GiB margin.")


def request(key, path, body=None, timeout=180):
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data, headers)
    with OPENER.open(req, timeout=timeout) as res:
        return json.load(res)


def wait_for_model(proc, key):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit("llama-server stopped before loading. See its error above.")
        try:
            if any(m["id"] == "local-pilot" for m in request(key, "/v1/models", timeout=2)["data"]):
                return
        except OSError:
            pass  # Connection refused / 503 while weights are loading.
        time.sleep(0.5)
    raise SystemExit("Model not ready in 180 seconds; check port 18462 and available RAM.")


def trial(key, case, condition):
    text = prompt(case, condition)
    row = {"task": case["task"], "condition": condition,
           "prompt_sha256": hashlib.sha256(text.encode()).hexdigest()}
    body = {"model": "local-pilot", "messages": [{"role": "user", "content": text}], **PROTOCOL["sampling"]}
    start = time.monotonic()
    try:
        result = request(key, "/v1/chat/completions", body)
        choice = result["choices"][0]
        usage = result["usage"]
        row.update(raw=choice["message"]["content"] or "", finish=choice["finish_reason"],
                   input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                   cached_tokens=result.get("timings", {}).get("cache_n"),
                   reasoning_tokens=usage.get("completion_tokens_details", {}).get("reasoning_tokens"))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        row.update(finish="error", error=f"{type(exc).__name__}: {exc}", raw="")
    row["seconds"] = round(time.monotonic() - start, 3)
    row["prediction"] = guess(row)
    row["correct"] = row["prediction"] == case["gold"]
    return row


def run(args):
    if sha(CASE_FILE) != PROTOCOL["case_file_sha256"]:
        raise SystemExit("The frozen case file changed. Restore the supplied cases.json.")
    if args.out.exists():
        raise SystemExit("Output exists. Choose a new --out to retain your previous run.")
    size = args.model.stat().st_size
    check_headroom(size)
    version = subprocess.run([args.server, "--version"], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, check=True).stdout
    build = next((line.strip() for line in version.splitlines() if "version:" in line), "unknown")
    metadata = {"model": args.model.name, "weight_bytes": size, "sha256": sha(args.model),
                "protocol_sha256": sha(HERE / "protocol.json"), "server_version": build,
                "python": platform.python_version(), "os": platform.system(), "one_case": args.case,
                "started_utc": datetime.now(timezone.utc).isoformat()}
    key = secrets.token_urlsafe(32)
    cmd = [args.server, "-m", str(args.model.absolute()), *PROTOCOL["server"]]
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = key
    start = time.monotonic()
    failed = 0
    with subprocess.Popen(cmd, env=env, creationflags=flags) as proc:
        try:
            wait_for_model(proc, key)
            metadata["load_seconds"] = round(time.monotonic() - start, 3)
            print(args.model.name, build, "loaded in", metadata["load_seconds"], "s", flush=True)
            with args.out.open("x", encoding="utf-8", newline="\n") as out:
                print(json.dumps({"meta": metadata}), file=out, flush=True)
                for case, condition in plan(args.case):
                    row = trial(key, case, condition)
                    row["peak_working_set_bytes"] = read_memory(proc)
                    print(json.dumps(row), file=out, flush=True)
                    print(row["task"], condition, repr(row["raw"]), row["finish"], row["seconds"], flush=True)
                    failed += row["finish"] != "stop"
        finally:
            if proc.poll() is None:
                proc.terminate()
    if failed:
        raise SystemExit(f"Recorded {failed} incomplete or failed requests, scored as misses. See {args.out.name}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="llama-server", help="llama-server executable or path")
    p.add_argument("--model", type=Path, required=True, help="Path to a local instruction-tuned GGUF")
    p.add_argument("--case", choices=[c["task"] for c in CASES], help="One task, both prompts; omit for all")
    p.add_argument("--out", type=Path, required=True, help="New JSONL file")
    run(p.parse_args())
