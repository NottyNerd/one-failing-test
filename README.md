# Can a failing test help a smaller local model catch up?

**Gemma 4 12B found the faulty line in 9 of 15 functions. With a failing test, it still got 9.** That left it one short of Qwen3.8 27B and five short of Gemma 4 31B, even when the larger models saw only the code.

The identical scores hid two changes worth looking at. They also raised a [routing question](#would-agreement-be-a-good-reason-to-skip-31b): could I trust 12B when it gave the same answer twice? To check the results or run your own model, jump to [Setup](#setup).

## One hit gained, one lost

Take `hanoi(1, 1, 3)`. There's one disk. It should go straight from peg 1 to peg 3. This function sends it to peg 2 instead.

```text
1: def hanoi(height, start=1, end=3):
2:     steps = []
3:     if height > 0:
4:         helper = ({1, 2, 3} - {start} - {end}).pop()
5:         steps.extend(hanoi(height - 1, start, helper))
6:         steps.append((start, helper))
7:         steps.extend(hanoi(height - 1, helper, end))
8:
9:     return steps
```

With the code alone, 12B picked **line 5**. I sent a fresh request with the same instructions and code, plus these four lines:

```text
Failing test (JSON):
Arguments: [1,1,3]
Expected: [[1,3]]
Actual: [[1,2]]
```

This time it picked **line 6**. That's the line the reference changes. The recursive calls in this example have height zero, so the only move comes from `steps.append`.

On `subsequences(1, 5, 3)` the opposite happened. The function returned `[]` instead of four triples. With code alone, 12B correctly identified the base case on **line 3**. With the failure, it picked the loop on **line 6**.

Across 45 pairs, 39 answers stayed put. Of the six that changed, one improved, one got worse, and four switched from one wrong line to another.

| Local model | Code only | With test | Gained / lost | Peak server RAM | Median seconds, code / test |
|---|---:|---:|---:|---:|---:|
| [Gemma 4 12B](gemma12.jsonl) | 9/15 | 9/15 | 1 / 1 | 7.37 GiB | 15.6 / 16.4 |
| [Gemma 4 31B](gemma31.jsonl) | 14/15 | 14/15 | 0 / 0 | 17.82 GiB | 33.2 / 38.1 |
| [Qwen3.8 27B](qwen27.jsonl) | 10/15 | 10/15 | 0 / 0 | 14.42 GiB | 22.5 / 29.1 |

The examples added 24.4% more input tokens for each Gemma and 26.2% for Qwen. All 90 replies were complete and parseable. [See every prediction side by side (PDF)](Results-and-guide.pdf) or inspect [the scored pairs](summary.json).

## Would agreement be a good reason to skip 31B?

**Post hoc replay, not a live router.** After the experiment I tried a rule on the saved answers. Ask Gemma 4 12B twice, once with code and once with the failing example. Accept a matching pair of valid line numbers. Otherwise use Gemma 4 31B's code-only answer. Run [replay.py](replay.py) with `python replay.py` to see every decision offline.

| Rule | 12B calls | 31B calls | Total calls | Correct | Sum of loaded request times |
|---|---:|---:|---:|---:|---:|
| Always use 31B, code only | 0 | 15 | 15 | 14/15 | 482.797 s |
| Escalate only on disagreement or invalid output | 30 | 3 | 33 | 11/15 | 631.547 s |

12B agreed on 12 functions. Eight were right. The four wrong agreements were `kth`, `lis`, `next_permutation` and `possible_change`. The fallback got all three disagreements right: `get_factors`, `hanoi` and `subsequences`. **Even a perfect fallback tops out at 11/15** because it never sees the four accepted mistakes. Direct 31B missed `possible_change` too, so the rule lost three hits relative to that baseline.

The two 12B passes alone took 238.078 + 283.844 = 521.922 seconds in the logs, already more than all 15 direct 31B calls. The three fallback requests add 109.625 seconds. That's a **serial estimate** from separate, already-loaded runs. It excludes loading, switching and overlap. It doesn't measure a running service, energy use or dollars.

Before tuning the fallback, check how many wrong answers the rule lets through. Here, agreement meant the same model repeated a line under two related prompts. It didn't provide an independent check.

### A failure site isn't always the line to change

For `possible_change([1, 5, 10, 25], 11)`, the expected count was `4`. The test prompt reported `ValueError` with no traceback. The relevant lines in [the original function](cases.json) were:

```text
5:     if total < 0:
6:         return 0
7:
8:     first, *rest = coins
9:     return possible_change(coins, total - first) + possible_change(rest, total)
```

All three models picked line 9 with code alone. With the test, 12B stayed on 9; 31B and Qwen picked 8. That's where unpacking an empty list fails. But if the balance is positive and no coins remain, there are zero ways to make change. The [reference](https://github.com/jkoppel/QuixBugs/blob/4257f44b0ff1181dedaedee6a447e133219fcebf/correct_python_programs/possible_change.py) adds `or not coins` to the guard on **line 5**. The recorded answers tell us which lines the models chose, not why.

## What went into the model

![QuixBugs to a frozen sample, then two fresh prompts to one local model at a time. Only the offline scorer receives the withheld reference lines and compares them with the predictions.](architecture.png)

[Editable Excalidraw drawing](architecture.excalidraw) · [Full-size PNG](architecture.png)

[prepare.py](prepare.py) compares the original and corrected functions and verifies the first failing example. [pilot.py](pilot.py) sends only the numbered buggy function, the same question and, for one condition, the example. Each request starts a new conversation. The model returns one number. [score.py](score.py) checks it offline against the changed line in the original file.

I measured **line selection**, not whether the model could fix a bug. These are short public functions; the models may have seen them in training. One case is worth 6.7 percentage points here. The one-hit gap with Qwen isn't enough to claim either model is generally better. I'd track which cases regress before deciding to add context across a whole workflow.

## Setup

Clone this repository or choose **Code → Download ZIP** and extract it. Install [Python 3.11 or newer](https://www.python.org/downloads/) and open PowerShell in the folder containing `score.py`. If Windows recognizes `py` but not `python`, substitute `py -3` in the commands below.

### Check the saved answers first

This part runs offline. It needs only Python, not a model, API key or pip packages.

```powershell
python --version
python score.py
python replay.py
python score.py --json my-summary.json
python -m unittest -q
```

`score.py` should show **9 → 9**, **14 → 14** and **10 → 10**. `replay.py` reconstructs the later policy decision for each function: **11/15 vs 14/15**. It accepts only matching predictions that parse and point to a nonblank line in the supplied function. The other commands rebuild [summary.json](summary.json) and check prompt pairing, parsing and rejection of incomplete or altered results.

The raw JSONL files for [Gemma 4 12B](gemma12.jsonl), [Gemma 4 31B](gemma31.jsonl) and [Qwen3.8 27B](qwen27.jsonl) each contain one metadata header and 30 trials. The scorer checks task order, prompt hashes and cache counters and recomputes the scores from raw answers.

The original [protocol.json](protocol.json) uses CRLF. [cases.json](cases.json) and the JSONL files use LF. The hashes cover bytes, so [`.gitattributes`](.gitattributes) disables newline conversion for those files. Don't reformat them before rescoring.

### Run one compatible model on CPU

I ran one GGUF at a time on Windows 11 x64, a Ryzen 7 PRO 8840HS with 61.8 GiB of OS-visible RAM, eight CPU threads, Python 3.12.10 and [llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435) (commit `0c93da0d7`). No GPU, API subscription or secret setup is needed.

Use an instruction-tuned GGUF with a supported chat template. To match the 12B run, get [gemma-4-12B-it-Q4_0.gguf from the pinned Hugging Face snapshot](https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/blob/501d13dba70e3c02b1b12c78fd9e6b08ad413960/gemma-4-12B-it-Q4_0.gguf) (6.72 GiB). Save it outside the repository and use its path below. Check the model's terms. The scripts don't download weights. A smaller compatible model is fine for your own comparison. For the 31B and 27B runs, see [source files, conversion commands and SHA-256 hashes](#exact-model-provenance). Their Q4_0 copies were requantized from Q8_0.

On Windows, the runner checks for at least the file size plus 3 GiB of **available** physical memory. That's about 9.73 GiB free for the 12B file. Other models may need more. Leave `127.0.0.1:18462` free. The script starts and stops `llama-server` on loopback, creates a temporary local key for the process, and disables GPU offload and online model loading.

Download and verify the Windows CPU runtime from the project folder:

```powershell
$url = 'https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-win-cpu-x64.zip'
curl.exe -fL $url -o llama-win.zip
if ((Get-FileHash .\llama-win.zip).Hash -ne '370cb8d2d0c1735a5fb83eec6d4a6916f39566b9fbb864baee9f0d409b47189c') { throw 'Wrong download' }
Expand-Archive .\llama-win.zip -DestinationPath .\engine
.\engine\llama-server.exe --version
```

For the matching 12B file, edit the path and verify the hash. If using a different model, check against its publisher's hash instead.

```powershell
$model = 'C:\models\gemma-4-12B-it-Q4_0.gguf'
if ((Get-FileHash $model).Hash -ne '3712b9bd32cae83a22f67ee7a4466d8d7a4f21646ac8a07d19bf9418e8767a70') { throw 'Unexpected model file' }
```

Run both `possible_change` prompts and score them:

```powershell
python pilot.py --server .\engine\llama-server.exe --model $model --case possible_change --out example.jsonl
python score.py example.jsonl
```

For the entire 15-task comparison on one model, omit `--case`:

```powershell
python pilot.py --server .\engine\llama-server.exe --model $model --out my-run.jsonl
python score.py my-run.jsonl --json my-results.json
```

If a compatible `llama-server` is on PATH, omit `--server`. I haven't tested macOS or Linux. Use a new output filename each time; the runner refuses to overwrite evidence. Don't mix trials from separate runs. Check the JSONL and server output for errors. A complete file with failed requests counts them as misses. Nothing executes a model's answer. `replay.py` reads the original three reports, not your one-model experiment.

The three original runs took **41 minutes** sequentially, including startup, hashing and teardown. The requests themselves took 8.7, 17.7 and 13.7 minutes respectively. The two weight conversions took another 97 and 81 seconds. This was a shared machine, not a controlled timing test.

## What changes between prompts?

Each request has a fresh conversation containing one user message. The template is literally:

```text
One line in this Python function contains a logic error. Which original line is most likely faulty? Reply with only its line number.

{code}
```

`{code}` is the buggy function only, including blank lines, prefixed by `<original one-based line>: `, with no trailing newline. The test arm appends two newlines and:

```text
Failing test (JSON):
Arguments: {args}
Expected: {expected}
Actual: {actual}
```

Arguments are a compact JSON array of positional arguments. Actual is a compact result or `{"error":"IndexError"}` / `{"error":"ValueError"}` with no stack or location. No reference source, path, test ID, answer key or extra hint appears. To inspect both exact prompts without inference:

```powershell
python -c "from pilot import plan,prompt; [print(prompt(c,k), '\n---') for c,k in plan('possible_change')]"
```

`protocol.json` is the pre-run specification. The same task order and sampling controls apply to all three runs. Alphabetical, adjacent pairs alternate which arm goes first. Each model uses its native GGUF chat template. Temperature 0, seed 42, thinking off, no cache reuse, one slot, 1,024-token context, maximum 32 generated tokens and grammar `root ::= [0-9]{1,4}`. The grammar does not encode which lines are eligible. Each stopped answer is stripped, checked for one to four ASCII digits and parsed in base 10. Only the original changed line scores. No retries, partial credit or execution-based scoring. Every miss remains in the denominator. With 15 tasks one net hit is 6.67 percentage points; a tie is not proof of equivalence.

## Why these 15 tasks?

The [QuixBugs](https://github.com/jkoppel/QuixBugs/tree/4257f44b0ff1181dedaedee6a447e133219fcebf) Python benchmark has 40 algorithm tasks. `cases.json` preserves the original function text, original first line, changed line, first failing JSON row, inputs, actual and expected results, plus all 25 exclusions. All 15 eligible tasks were used; no cases were selected from model results.

- Nine have no JSON cases. Twelve have a `while` loop, generator or nested function. Those forms were excluded conservatively to avoid hangs and special evaluation semantics.
- `gcd` has non-progressing recursion. `longest_common_subsequence` can have nonunique valid outputs. `quicksort` could put duplicates in either partition. `powerset` differs on another physical line as well as the faulty line.
- A buggy function and the active corrected function must have equal length and differ on exactly one physical line where a statement starts. The gold number comes from the original buggy file, not the corrected file. Trailing module documentation and alternate solutions are omitted.
- Read upstream JSON lines in order. Verify the corrected output against each expected value through the first mismatch in the buggy output; repeat the buggy mismatch to check stability. Tuple outputs are normalized as JSON arrays. Thirteen cases return a wrong value and two raise an exception. No traceback enters a prompt.

Rebuilding is optional; the supplied runner only reads `cases.json`. To check the data from scratch:

```powershell
python prepare.py --check
```

This downloads the pinned ZIP into memory and verifies the entire archive SHA-256 before running any upstream code. For offline use, pass `--archive PATH` with the same ZIP. It executes only the reviewed algorithm definitions from that archive, in isolated Python child processes with a five-second limit per task. This is a reproducibility guard, not a sandbox for untrusted programs. Do not substitute an unreviewed archive. Omitting `--check` regenerates the JSON and license. Preserve file bytes: changing line endings in the frozen JSON files invalidates their hashes.

## Exact model provenance

The 12B weights were already Q4_0. The larger Q8_0 files didn't fit comfortably in available RAM, so I requantized separate copies to Q4_0 using the same release's `llama-quantize`. The originals stayed intact. These are the public input snapshots:

| Model source | Input filename | Input SHA-256 |
|---|---|---|
| [ggml-org/gemma-4-12B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/tree/501d13dba70e3c02b1b12c78fd9e6b08ad413960) | `gemma-4-12B-it-Q4_0.gguf` | `3712b9bd32cae83a22f67ee7a4466d8d7a4f21646ac8a07d19bf9418e8767a70` |
| [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF/tree/f39d380138390ea246513ff0f087352f3cfc3a1b) | `gemma-4-31B-it-Q8_0.gguf` | `fcd52cebacb165a98df5abe6fb70dbf076835f4a06e064ffb33dd739b8835c9c` |
| [ggml-org/Qwen3.8-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/tree/c1869413dece09109e55b7dcc2c77ef382b0d0bd) | `Qwen3.8-27B-Q8_0.gguf` | `6bc9e7220d8400574fd62df25f04a961cb5cbb0d766cf0118c21c36c0059c35a` |

If reproducing the conversions, work on copies and specify **new output filenames**. The original files are about 30.4 and 26.6 GiB. The two derived files need a further 30.9 GiB together. These conversions are not needed to try your own model.

```powershell
.\engine\llama-quantize.exe --allow-requantize --max-buffer-size 256 .\gemma-4-31B-it-Q8_0.gguf .\gemma-4-31B-it-Q4_0.gguf Q4_0 5
.\engine\llama-quantize.exe --allow-requantize --max-buffer-size 256 .\Qwen3.8-27B-Q8_0.gguf .\Qwen3.8-27B-Q4_0.gguf Q4_0 5
Get-FileHash .\*Q4_0.gguf
```

The local conversions were sequential, below normal priority, with a 3 GiB Windows working-set cap on the converter. Gemma 31B output: `de7ede29d084241f5e8a19dcce32b1247cb7c1130c5d35ba3653690560f042e2`. Qwen 27B output: `6d6967dafa964bdf5cd0bc24df27af42532af88f5a7b01e7424cec9821e8ff4a`. Each JSONL header records the SHA-256 of the actual model used.

## Reading the result responsibly

The test host was Windows 11 x64 build 26310, AMD Ryzen 7 PRO 8840HS (8 cores / 16 threads), 61.8 GiB OS-visible RAM. Radeon 780M integrated graphics were not used. One model at a time, eight CPU threads, below-normal Windows process priority. `protocol.json` contains every server flag. Load time is process start through model readiness, excluding the hash check. Request time is local wall time from sending the loaded-model request through parsing the reply. Peak memory is the maximum observed Windows server process peak working set, not system-wide RAM or VRAM. Token counts are per model's tokenizer including the chat wrapper, not money or energy.

The within-model pair isolates the addition of **this complete example**, not whether the extra tokens, expected result or actual result mattered separately. The functions are short, public and potentially present in training data. Exact reference lines can penalize alternative diagnoses. Architecture, tokenizer, native template and quantization history differ; a shared Q4_0 label does not eliminate those differences. CPU load, builds, RAM and hardware can change timing and even deterministic decoding. Do not extrapolate to patch quality, private production code or an overall model ranking.

## Attribution

The [QuixBugs code and examples](https://github.com/jkoppel/QuixBugs) are copyright 2017–2019 James Koppel and supplied under the [upstream MIT license](QuixBugs-LICENSE.txt). That notice applies to the upstream material. No model weights or runtime binaries are included.
