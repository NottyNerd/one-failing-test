"""Optional: regenerate cases.json from the reviewed, pinned QuixBugs archive."""

import argparse
import ast
import hashlib
import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "4257f44b0ff1181dedaedee6a447e133219fcebf"
URL = f"https://codeload.github.com/jkoppel/QuixBugs/zip/{REV}"
SHA = "0926648bc8bb4a027428785c5fbb8e36acae4555e4beec181934859d53298c62"
EXCEPTIONS = {
    "gcd": "non-progressing recursion",
    "longest_common_subsequence": "multiple valid longest outputs",
    "quicksort": "either partition can accept duplicates; alternative fault lines",
}


def function(source, name):
    fn, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    lines = source.splitlines()[fn.lineno - 1:fn.end_lineno]
    return fn, lines


def evaluate(fn, args):
    # The caller has verified the entire upstream archive against the pinned SHA.
    # No prompt, completion or externally supplied function body enters here.
    namespace = {}
    unit = ast.Module(body=[fn], type_ignores=[])
    exec(compile(unit, "<reviewed QuixBugs function>", "exec"), namespace)
    try:
        return {"value": json.loads(json.dumps(namespace[fn.name](*args)))}
    except (IndexError, ValueError) as error:
        return {"error": type(error).__name__}


def read(archive, relative):
    return archive.read(f"QuixBugs-{REV}/{relative}").decode("utf-8")


def screen(archive, name):
    tests = f"json_testcases/{name}.json"
    if f"QuixBugs-{REV}/{tests}" not in archive.namelist():
        return "no JSON cases"
    buggy, lines = function(read(archive, f"python_programs/{name}.py"), name)
    ref, good = function(read(archive, f"correct_python_programs/{name}.py"), name)
    if any(isinstance(n, (ast.While, ast.Yield, ast.YieldFrom)) or
           (isinstance(n, ast.FunctionDef) and n is not buggy) for n in ast.walk(buggy)):
        return "while loop, nested function or generator"
    if name in EXCEPTIONS:
        return EXCEPTIONS[name]
    edits = [i for i, (a, b) in enumerate(zip(lines, good)) if a != b]
    if len(lines) != len(good) or len(edits) != 1:
        return "not one physical-line substitution"
    gold = buggy.lineno + edits[0]
    if not any(n.lineno == gold for n in ast.walk(buggy) if isinstance(n, ast.stmt)):
        return "no statement starts at changed line"
    return buggy, lines, ref, gold, read(archive, tests).splitlines()


def first_failure(archive, name):
    buggy, lines, ref, gold, tests = screen(archive, name)
    for index, line in enumerate(tests, 1):
        if not line.strip():
            continue
        args, expected = json.loads(line)
        if evaluate(ref, json.loads(line)[0]) != {"value": expected}:
            return "reference did not reproduce the dataset expectation"
        actual = evaluate(buggy, json.loads(line)[0])
        if actual == {"value": expected}:
            continue
        if evaluate(buggy, json.loads(line)[0]) != actual:
            return "non-repeatable failure"
        return {"task": name, "first_line": buggy.lineno, "lines": lines, "gold": gold,
                "test_row": index, "args": args, "expected": expected, "actual": actual}
    return "no failure"


def build(archive, raw):
    names = sorted(Path(k).stem for k in archive.namelist()
                   if "/python_programs/" in k and k.endswith(".py")
                   and not k.endswith(("_test.py", "/node.py")))
    excluded, cases = {}, []
    for name in names:
        result = screen(archive, name)
        if not isinstance(result, str):
            try:
                process = subprocess.run([sys.executable, "-I", "-B", __file__, "--worker", name],
                                         input=raw, capture_output=True, check=True, timeout=5)
                result = json.loads(process.stdout)
            except subprocess.TimeoutExpired:
                result = "exceeded five-second task limit"
        if isinstance(result, str):
            excluded[name] = result
        else:
            cases.append(result)
    return {"revision": REV, "archive_sha256": SHA, "excluded": excluded, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Existing pinned ZIP, otherwise download it")
    parser.add_argument("--check", action="store_true", help="Compare with bundled cases, without writing")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        raw = sys.stdin.buffer.read()
    elif args.archive:
        raw = args.archive.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as r:
            raw = r.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise SystemExit("Archive checksum mismatch. Aborting before executing dataset code.")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if args.worker:
            print(json.dumps(first_failure(archive, args.worker)))
            return
        data = build(archive, raw)
        license_text = read(archive, "LICENSE")
    target = HERE / "cases.json"
    notice = HERE / "QuixBugs-LICENSE.txt"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8")) != data or notice.read_text(encoding="utf-8") != license_text:
            raise SystemExit("Prepared cases or license differ from the pinned source.")
        print("All cases, exclusions and the upstream license match.")
    else:
        target.write_bytes((json.dumps(data, indent=2) + "\n").encode())
        notice.write_bytes(license_text.encode())
    print(len(data["cases"]), "included;", len(data["excluded"]), "excluded")


if __name__ == "__main__":
    main()
