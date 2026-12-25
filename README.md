# broke-dev-crew

> A 4-agent CrewAI engineering squad with a Gradio 6 control room — run it with your own paid API keys (BYOK), free-tier cloud APIs, or local Ollama.

`broke-dev-crew` turns plain-English requirements into a flat-directory Python stdlib backend, a Gradio 6 frontend (`app.py`), and a passing `unittest` suite (`test_backend.py`) inside an isolated `sandbox/`.

It is the full-featured sibling to [`broke-dev-crew-intern`](https://github.com/kevintyan/broke-dev-crew-intern) (the stripped-down, 0-tool, 100% local Ollama stress test).

---

## Screenshots

### Gradio 6 Control Room & Timed Trace
![Broke Dev Crew Control Room](assets/control-room.png)

### Generated App (`sandbox/app.py`)
![Generated Pomodoro App](assets/generated-app.png)

## Key Features

* **BYOK + Free Tier + Local Ollama:** Supports `openai/`, `gemini/`, `openrouter/`, and `ollama/` via CrewAI's native providers (no LiteLLM required). Enter keys in the UI or via `.env`.
* **Hierarchical or Sequential Toggle:**
  * **Hierarchical** (`Engineering Manager` + 4 workers) for strong BYOK models that handle delegation reliably.
  * **Sequential** (4 workers, 0 manager overhead) for free-tier APIs and local Ollama.
* **Dynamic Per-Role Model Routing:** Assign different models per role live in the Gradio UI (or apply one model to all roles in one click), with lazy LLM initialization so unused providers never require keys.
* **Resumable Checkpoints & Deliverable Guardrails:** Saves progress per stage in `sandbox/_checkpoint.json` (`Run Next Stage Only`, `Resume Remaining Stages`, `Fresh Full Build`, or `Dry-Run Mock`) and blocks false-positive checkpoints when a stage finishes without writing its expected file.
* **Rate-Limit Resilience:** Automatic OpenRouter `429` → Gemini failover (when configured), consecutive error auto-stop, and dynamic idle timeouts (`120s` cloud / `600s` Ollama).
* **Live Timed Trace UI & Browser Persistence:** Collapsible `gr.Chatbot` execution cards showing live spinners and per-action durations for every LLM and tool call, plus `gr.BrowserState` persistence for your last requirements, process mode, and traces (API keys are never stored in browser storage).

---

## Architecture

| Stage | Agent Role | Tools | Output | Verification |
| :--- | :--- | :--- | :--- | :--- |
| **0. Manager *(Hierarchical only)*** | Engineering Manager | None (delegation only) | Orchestrates workers | Enforces scope cuts & handoffs |
| **1. `spec_task`** | Technical Architect | None (`output_file`) | `sandbox/spec.md` | Scope cuts (`Approved` / `Simplified` / `Cut`) + module signatures + Gradio 6 contract |
| **2. `code_task`** | Backend Engineer | Sandbox file + `run_python` | `sandbox/<module>.py` | Stdlib-only backend + smoke check + deliverable guard |
| **3. `frontend_task`** | Frontend Engineer | Sandbox file + `run_python` | `sandbox/app.py`, `sandbox/_validate.py` | Auto-validation on save (`build_demo()`, `LAUNCH_KWARGS`, Gradio 6 rules) |
| **4. `test_task`** | Test Engineer | Sandbox file + `run_python` | `sandbox/test_backend.py`, `sandbox/test_summary.md` | `unittest` execution against backend + regression check on `_validate.py` |

---

## Project Structure

```text
broke-dev-crew/
├── app.py                            # Gradio 6 Control Room UI (BYOK, Process toggle, timed trace)
├── pyproject.toml
├── .env.example
├── README.md
├── sandbox/                          # Generated app, tests, spec.md, _checkpoint.json
└── src/broke_dev_crew/
    ├── config/
    │   ├── agents.yaml               # Engineering Manager + 4 lean workers
    │   └── tasks.yaml                # 4-stage sequential/hierarchical task definitions
    ├── tools/
    │   └── sandbox_tools.py          # Flat-directory file tools, run_python, Gradio 6 auto-validator
    ├── crew.py                       # RunConfig, native provider LLM router, Crew builder
    ├── process_runner.py             # Subprocess worker, event-bus timing, checkpoint guardrails
    ├── mock_runner.py                # 0-token dry-run pipeline
    └── main.py                       # CLI entrypoint
```

---

## Real-World Notes (Free Tier vs. BYOK)

Tested end-to-end on the **Pomodoro + Task Queue** preset strictly on free-tier APIs (`Sequential` mode, `gemini/gemini-3.1-flash-lite` + `openrouter/recursive/flint-v1.1:free`):

* **What works at `$0`:** All 4 stages completed (`spec.md`, `engine.py`, `app.py` passing `_validate.py`, and `test_backend.py` passing `4/4` `unittest` cases in `0.005s`).
* **Where free models hit limits:** Free-tier coding models can emit quirky tool-call patterns (which is why deliverable verification and `Sequential` mode exist) and tend to produce plain, minimally styled Gradio layouts.
* **When to plug in BYOK:** Use paid models (`openai/gpt-4o`, `gemini/gemini-2.5-pro`, `openrouter/anthropic/claude-sonnet-4`) for `Hierarchical` mode, polished UI layouts, and the harder presets (e.g., *Client & Invoice Tracker* or *Inventory & Order Ledger*).

---

## Quick Start

### 1. Prerequisites
* Python `3.12` and [`uv`](https://docs.astral.sh/uv/)
* At least one API key (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `OPENROUTER_API_KEY`), **or** [Ollama](https://ollama.com/) running locally.

### 2. Install & Configure
```bash
git clone [https://github.com/kevintyan/broke-dev-crew.git](https://github.com/kevintyan/broke-dev-crew.git)
cd broke-dev-crew
cp .env.example .env
uv sync
```

Fill in whichever provider key(s) you plan to use in `.env` (or leave `.env` blank and paste keys directly into the Gradio UI).

### 3. Launch the Gradio 6 Control Room
```bash
uv run python app.py
```

Inside the UI:
1. Pick one of the 5 built-in presets (**Easy → Complex**) or enter your own requirements.
2. Choose **Hierarchical** (strong BYOK) or **Sequential** (Free Tier / Ollama).
3. Select models per role (format: `provider/model`, e.g., `openai/gpt-4o-mini`, `gemini/gemini-3.1-flash-lite`, `openrouter/anthropic/claude-sonnet-4`, `ollama/qwen2.5:3b`).
4. Run **Dry-Run Mock (0 tokens)** first to verify the UI, then switch to **Run Next Stage Only** or **Fresh Full Build**.

### 4. Run the Generated App & Tests
```bash
# Launch the generated Gradio 6 app
uv run python sandbox/app.py

# Re-run the generated unit tests
uv run python -m unittest discover -s sandbox -p "test_*.py" -v
```

### Optional: CLI Mode
```bash
uv run broke-dev-crew
```