# think-trim

Quantify wasted thinking tokens in local LLM reasoning traces (`<think>` / `message.thinking`) and recommend tighter `num_predict` cutoffs.

**100% local, zero dependencies.** Pure Python 3 standard library — no `pip install`, no telemetry, no external fonts or scripts in generated reports.

## Quick start

```bash
python3 run.py demo
```

Actual output on the bundled sample batch ([examples/sample_traces.jsonl](examples/sample_traces.jsonl)):

```text
==============================================================================
think-trim :: reasoning trace waste report
==============================================================================
Traces: 6  |  Truncated: 1  |  Passed: 4/6  |  Models: deepseek-r1:8b, qwen3:14b, qwen3:8b, qwq:32b
Thinking tokens: 2,145  |  Wasted: 1,225 (57.1%)  |  Avg to convergence: 308 tok

Breakdown  [#####################~~~~~~~~~~~~~~!!!!!!.......]   57.1% waste
  # useful    920 (42.9%)   ~ hedge    649 (30.3%)   ! loop    277 (12.9%)   . tail    299 (13.9%)

Worst-offender traces
------------------------------------------------------------------------------
Trace                    Model           Think   Use   Hdg  Loop  Tail  Waste  Conv@  Stat
------------------------------------------------------------------------------
hedge_regex_email        qwen3:14b         416   109   307     0     0  73.8%    416  PASS
truncated_dp_knapsack    deepseek-r1:8b    640   229   299   112     0  64.2%   none TRUNC
tail_rate_limiter        qwen3:8b          428   155     0     0   273  63.8%    155  PASS
loop_sql_join            deepseek-r1:8b    360   195     0   165     0  45.8%    360  PASS
mixed_json_parser        qwq:32b           181   112    43     0    26  38.1%    155  FAIL
clean_fibonacci          qwen3:8b          120   120     0     0     0   0.0%    120  PASS

Recommended num_predict (buffer = +64 tok, n = 6)
------------------------------------------------------------------------------
Current total (think + answer): avg 404 tok  |  max 640 tok
  p50 (aggressive):   392 tok   (est. 20.3% token savings)
  p75 (balanced)  :   536 tok   (est.  4.3% token savings)
  p90 (safe)      :   629 tok   (est.  0.5% token savings)
==============================================================================
```

Generate a dark-mode SVG chart and standalone HTML step-by-step timeline:

```bash
python3 run.py demo \
  --svg examples/demo_chart.svg \
  --html examples/demo_report.html
```

## Real 4-Model Live Capture (M4 MacBook Air, 24 GB Local Ollama)

Captured live via local Ollama (`num_predict=4096`, `think=True`) across **4 model families** (`Qwen3-4B`, `Qwen3-8B`, `Gemma4-12B`, `GPT-OSS-20B`):

```text
Traces: 14  |  Truncated: 6  |  Models: gemma4:12b, gpt-oss:20b, Qwen3-4B-Q4, qwen3:8b
Thinking tokens: 34,153  |  Wasted: 17,976 (52.6%)  |  Avg to convergence: 2334 tok

Breakdown  [#######################~~~!!!!!!!!!!!!!!!!!!!!!.]   52.6% waste
  # useful 16,177 (47.4%)   ~ hedge  2,121 ( 6.2%)   ! loop 14,977 (43.9%)   . tail    878 ( 2.6%)
```

| Model | Traces | Truncated | Think Tok | Wasted Tok | Waste % | Loop / Hedge / Tail |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-Q4` | 6 | 6/6 | 24,576 | 14,482 | **58.9%** | 12,940 / 1,542 / 0 |
| `gpt-oss:20b` | 6 | 0/6 | 5,869 | 2,302 | **39.2%** | 1,111 / 313 / 878 |
| `gemma4:12b` | 1 | 0/1 | 1,153 | 440 | **38.2%** | 336 / 104 / 0 |
| `qwen3:8b` | 1 | 0/1 | 2,555 | 752 | **29.4%** | 590 / 162 / 0 |

Single worst-offender trace across all 4 models: **`gpt-oss:20b` on `expr_precedence` hit 86.6% waste** (converged at token 325, then emitted 612 loop + 878 post-convergence tail tokens). On `glob_dp_complexity`, `Qwen3-4B` burned **75.7%** of its 4,096-token budget in circular loops and truncated with zero code, while `gemma4:12b` finished in 1,153 tokens (**38.2%** waste) and `qwen3:8b` finished in 2,555 tokens (**29.4%** waste).

![Live 4-Model Thinking Waste Chart](examples/live_capture_4model_waste_chart.svg)

## How it works

Each trace is split deterministically into logical steps (paragraphs, bullets, sentences, preserving fenced code blocks) and classified into four buckets:

| Category | Bar | Color | Meaning |
|---|---|---|---|
| `useful` | `#` | Green | New reasoning steps before convergence |
| `hedge` | `~` | Amber | Filler / backtracking spirals (`wait`, `actually`, `hmm`, `hold on`, `let me double check`, `on second thought`, `re-check`) |
| `loop` | `!` | Red | High content-token Jaccard (`>= 0.55`), repeated 3-gram overlap (`>= 0.60`), or exact repeat of an earlier step |
| `tail` | `.` | Gray | Post-convergence steps emitted after the model already reached its final answer (detected via convergence phrases + answer-token overlap) |

- **Token counts:** scaled proportionally from `eval_count` (or `usage.completion_tokens`) when present; otherwise estimated via `chars / 4`. Step totals always sum exactly to the trace total via largest-remainder allocation.
- **Truncation:** flagged when `done_reason == "length"`, an unclosed `<think>` tag is found, or final answer content is empty alongside non-empty thinking.
- **`num_predict` recommendations:** computes `p50`, `p75`, and `p90` of `tokens_to_convergence + estimated_answer_tokens + safety_buffer` (default buffer `64`), plus estimated percentage token savings against current total tokens.

## Supported input formats

1. **Ollama / `sleep-scale` JSONL** — `message.thinking`, `message.content`, `done_reason`, `eval_count`, `passed`, `task_id`, `model`, or top-level `thinking`. Malformed JSONL lines are skipped with a warning on stderr.
2. **Generic JSON / JSONL** — single object, JSON array, or wrapped dict (`traces`, `records`, `results`, `items`, `data`) containing `thinking`, `reasoning`, `reasoning_content`, `thought`, `content`, `response`, `output`, or `text`.
3. **Markdown / plain text** — containing `<think>...</think>` blocks (including unclosed `<think>`), or raw trace text when passing `--raw`.
4. **Directories** — recursively scans `.jsonl`, `.json`, `.md`, `.txt`, and `.log` in sorted order.

## CLI reference

### `analyze`

```bash
python3 run.py analyze <paths...> [--raw] [--buffer 64] [--top 10] \
  [--svg chart.svg] [--html report.html] [--json] [--out-json report.json]
```

### `demo`

```bash
python3 run.py demo [--buffer 64] [--top 10] \
  [--svg chart.svg] [--html report.html] [--json] [--out-json report.json]
```

### `capture` (optional Ollama `/api/chat` helper)

```bash
python3 run.py capture \
  --model qwen3:8b \
  --prompts prompts.txt \
  --out traces.jsonl \
  [--host http://127.0.0.1:11434] \
  [--timeout 120] \
  [--num-predict 1024] \
  [--temperature 0.2] \
  [--system "Be concise."] \
  [--no-think]
```

- Reads `OLLAMA_HOST` when `--host` is omitted (default: `http://127.0.0.1:11434`).
- Enforces a hard per-request timeout.
- Appends each JSONL record incrementally with `flush()` + `os.fsync()`.
- Automatically retries once without `"think": true` if Ollama returns HTTP 400 mentioning `think`.

## Running tests

```bash
python3 -m unittest discover -s tests -t . -v
```

## Related Zero-Dep Local AI Tools
- **[sleep-scale](https://github.com/ro-rbl/sleep-scale)** — Local Ollama test-time compute scaling harness (20 Python tasks, 6 strategies, best-draft critic loop).
- **[mcp-diet](https://github.com/ro-rbl/mcp-diet)** — Audit MCP server token-tax receipts, bloat/overlap flags, and context savings 100% locally.
- **[cite-or-die](https://github.com/ro-rbl/cite-or-die)** — Local private PDF & records researcher enforcing deterministic verbatim quote verification.
- **License:** [MIT](LICENSE)
