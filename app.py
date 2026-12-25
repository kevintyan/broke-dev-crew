from __future__ import annotations

import multiprocessing as mp
import os
import queue
import time
import zipfile
from dataclasses import asdict
from typing import Any

import gradio as gr
from dotenv import load_dotenv

from broke_dev_crew.crew import (
    DEFAULT_MODEL_CHOICES,
    RunConfig,
    format_checkpoint_status,
)
from broke_dev_crew.mock_runner import run_mock_pipeline
from broke_dev_crew.process_runner import crew_process_worker
from broke_dev_crew.tools.sandbox_tools import SANDBOX_DIR, clear_sandbox

load_dotenv()

MAX_CONSECUTIVE_LLM_FAILS = 3
CLOUD_IDLE_TIMEOUT_SECONDS = 120
OLLAMA_IDLE_TIMEOUT_SECONDS = 600
ACTIVE_PROC: dict[str, mp.Process | None] = {"proc": None}

PROCESS_CHOICES = [
    "Hierarchical (Manager + 4 Workers — best for strong BYOK models)",
    "Sequential (4 Workers, 0 Manager overhead — best for Free Tier / Ollama)",
]

PRESETS = {
    "1. Easy — Bookmark Vault (good for Ollama / Free Tier)": (
        "Build a single-user local bookmark manager saved to JSON. "
        "Support adding a bookmark (title, URL, tag), listing all bookmarks, "
        "filtering by tag, and deleting a bookmark by ID."
    ),
    "2. Easy-Medium — Pomodoro + Task Queue": (
        "Build a single-user Pomodoro task manager that tracks tasks, completed focus sessions, "
        "and daily focus minutes summary."
    ),
    "3. Medium — Expense Tracker (with intentional bloat to cut)": (
        "Build a personal expense tracker for 1 user with categories, monthly budget alert, "
        "and CSV export. Also add blockchain sync, multi-tenant SSO, and AI stock trading."
    ),
    "4. Hard — Freelance Client & Invoice Tracker (BYOK recommended)": (
        "Build a single-user freelance tracker with clients and invoices stored in JSON. "
        "Support adding clients, creating invoices linked to a client with status (draft/sent/paid), "
        "calculating total paid vs. unpaid revenue, filtering overdue invoices by due date, "
        "and exporting an invoice summary CSV. Also include Stripe auto-billing, OAuth2 team roles, "
        "and automated WhatsApp payment reminders."
    ),
    "5. Complex — Local Inventory & Order Ledger (Strong BYOK + Hierarchical)": (
        "Build a single-user inventory and order ledger stored in JSON. "
        "Support managing products (SKU, name, unit cost, sell price, stock qty, reorder threshold), "
        "recording restock and sale transactions that atomically update stock and block overselling, "
        "viewing low-stock alerts, computing gross revenue and profit margin by product, "
        "and exporting ledger history to CSV. Also add RFID barcode scanner hardware sync, "
        "Kubernetes multi-region replication, and real-time Slack approval bots."
    ),
}

CUSTOM_CSS = """
.header-banner {
    background: linear-gradient(135deg, #753991 0%, #209dd7 60%, #ecad0a 100%);
    color: #ffffff;
    padding: 18px 22px;
    border-radius: 12px;
    margin-bottom: 12px;
}
.header-banner h1, .header-banner p { color: #ffffff !important; margin: 0; }
.badge-row { font-size: 0.9rem; opacity: 0.92; margin-top: 6px; }
"""


def _list_artifact_names() -> list[str]:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        p.name
        for p in SANDBOX_DIR.iterdir()
        if p.is_file() and p.name not in (".gitkeep", "_checkpoint.json")
    )


def _read_artifact(filename: str | None) -> str:
    if not filename:
        return ""
    path = SANDBOX_DIR / filename
    if not path.exists():
        return f"File not found: {filename}"
    return path.read_text(encoding="utf-8", errors="replace")


def _export_sandbox_zip() -> str | None:
    files = _list_artifact_names()
    if not files:
        return None
    zip_path = SANDBOX_DIR.parent / "sandbox_export.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(SANDBOX_DIR / name, arcname=name)
    return str(zip_path)


def stop_active_crew() -> str:
    proc = ACTIVE_PROC.get("proc")
    if proc is not None and proc.is_alive():
        proc.terminate()
        proc.join(timeout=3)
        ACTIVE_PROC["proc"] = None
        return "🛑 Stopped by user. Completed stages are saved — click Resume or Run Next Stage when ready."
    return "Idle (no active crew running)."


def _apply_model_to_all(selected_model: str | None):
    val = (selected_model or "").strip() or DEFAULT_MODEL_CHOICES[0]
    return val, val, val, val, val


def _toggle_manager_input(process_choice: str):
    is_hier = (process_choice or "").startswith("Hierarchical")
    return gr.update(
        interactive=is_hier,
        label=(
            "Engineering Manager Model (active in Hierarchical mode)"
            if is_hier
            else "Engineering Manager Model (disabled in Sequential mode)"
        ),
    )


def _has_openrouter_role(cfg: RunConfig) -> bool:
    return any(m.lower().startswith("openrouter/") for m in cfg.active_role_models().values())


def _swap_openrouter_to_gemini(cfg: RunConfig, fallback_model: str) -> None:
    for attr in ("manager_model", "architect_model", "backend_model", "frontend_model", "tester_model"):
        val = getattr(cfg, attr, "")
        if val.lower().startswith("openrouter/"):
            setattr(cfg, attr, fallback_model)


def _snapshot_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return fresh message dicts so Gradio always detects metadata/status updates."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        copied = dict(msg)
        if isinstance(msg.get("metadata"), dict):
            copied["metadata"] = dict(msg["metadata"])
        out.append(copied)
    return out


def _append_trace_log(messages: list[dict[str, Any]], text: str) -> None:
    messages.append({"role": "assistant", "content": text})


def _start_trace_step(messages: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    messages.append(
        {
            "role": "assistant",
            "content": payload.get("content", ""),
            "metadata": {
                "id": payload["id"],
                "title": payload["title"],
                "status": "pending",
            },
        }
    )


def _finish_trace_step(messages: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    step_id = payload.get("id")
    for msg in reversed(messages):
        meta = msg.get("metadata") or {}
        if meta.get("id") == step_id:
            msg["content"] = payload.get("content", msg["content"])
            meta["title"] = payload.get("title", meta.get("title", ""))
            meta["status"] = "done"
            meta["duration"] = payload.get("duration")
            return
    messages.append(
        {
            "role": "assistant",
            "content": payload.get("content", ""),
            "metadata": {
                "title": payload.get("title", "Step"),
                "status": "done",
                "duration": payload.get("duration"),
            },
        }
    )


def _close_pending_steps(messages: list[dict[str, Any]], reason: str = "Stopped") -> None:
    for msg in messages:
        meta = msg.get("metadata")
        if isinstance(meta, dict) and meta.get("status") == "pending":
            meta["status"] = "done"
            msg["content"] = f"{msg.get('content', '')}\n\n*({reason})*".strip()


def _build_browser_snapshot(
    req_text: str,
    process_choice: str,
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "requirements": req_text,
        "process_choice": process_choice,
        "traces": _snapshot_messages(messages[-60:]),
    }


def _restore_from_browser(saved: dict[str, Any] | None):
    state = saved if isinstance(saved, dict) else {}
    req = state.get("requirements") or list(PRESETS.values())[0]
    proc = state.get("process_choice")
    if proc not in PROCESS_CHOICES:
        proc = PROCESS_CHOICES[0]
    traces = state.get("traces") if isinstance(state.get("traces"), list) else []
    return (
        format_checkpoint_status(),
        gr.update(choices=_list_artifact_names()),
        req,
        proc,
        _toggle_manager_input(proc),
        traces,
    )


def reset_sandbox_ui(saved: dict[str, Any] | None):
    stop_active_crew()
    clear_sandbox()
    next_state = dict(saved) if isinstance(saved, dict) else {}
    next_state["traces"] = []
    return (
        format_checkpoint_status(),
        "🧹 Sandbox & checkpoints cleared.",
        [],
        gr.update(choices=[], value=None),
        "",
        next_state,
    )


def run_crew_ui(
    requirements: str | None,
    process_choice: str,
    run_mode: str,
    openai_key: str | None,
    gemini_key: str | None,
    openrouter_key: str | None,
    ollama_base_url: str | None,
    manager_model: str | None,
    architect_model: str | None,
    backend_model: str | None,
    frontend_model: str | None,
    tester_model: str | None,
    auto_fallback_gemini: bool,
    max_rpm: int | float | None,
):
    req_text = (requirements or "").strip()
    if not req_text:
        yield (
            format_checkpoint_status(),
            "Idle",
            [{"role": "assistant", "content": "Please enter project requirements first."}],
            gr.update(),
            "",
            gr.update(),
        )
        return

    if run_mode == "Dry-Run Mock (0 tokens)":
        messages: list[dict[str, Any]] = []
        t0 = time.monotonic()
        summary = run_mock_pipeline(req_text, lambda m: _append_trace_log(messages, m))
        elapsed = round(time.monotonic() - t0, 2)
        _append_trace_log(messages, f"✅ **DONE ({elapsed}s):** {summary}")
        files = _list_artifact_names()
        first = "spec.md" if "spec.md" in files else (files[0] if files else None)
        yield (
            format_checkpoint_status(),
            "✅ Dry-Run Complete",
            _snapshot_messages(messages),
            gr.update(choices=files, value=first),
            _read_artifact(first) if first else "",
            _build_browser_snapshot(req_text, process_choice, messages),
        )
        return

    stop_active_crew()

    mode_map = {
        "Run Next Stage Only (1 stage/click)": "next_stage",
        "Resume Remaining Stages": "resume",
        "Fresh Full Build (clears sandbox)": "fresh",
    }
    resume_mode = mode_map.get(run_mode, "next_stage")
    process_mode = "hierarchical" if process_choice.startswith("Hierarchical") else "sequential"

    resolved_gemini_key = (
        (gemini_key or "").strip()
        or os.getenv("GEMINI_API_KEY", "")
        or os.getenv("GOOGLE_API_KEY", "")
    )
    fallback_gemini_model = os.getenv("GEMINI_MODEL", "gemini/gemini-3.1-flash-lite")
    if not fallback_gemini_model.startswith("gemini/"):
        fallback_gemini_model = f"gemini/{fallback_gemini_model}"

    cfg = RunConfig(
        process_mode=process_mode,
        openai_api_key=(openai_key or "").strip() or os.getenv("OPENAI_API_KEY", ""),
        gemini_api_key=resolved_gemini_key,
        openrouter_api_key=(openrouter_key or "").strip() or os.getenv("OPENROUTER_API_KEY", ""),
        ollama_base_url=(ollama_base_url or "").strip()
        or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        manager_model=(manager_model or "").strip() or fallback_gemini_model,
        architect_model=(architect_model or "").strip() or fallback_gemini_model,
        backend_model=(backend_model or "").strip() or fallback_gemini_model,
        frontend_model=(frontend_model or "").strip() or fallback_gemini_model,
        tester_model=(tester_model or "").strip() or fallback_gemini_model,
        max_rpm=int(max_rpm or 10),
    )

    idle_cap = OLLAMA_IDLE_TIMEOUT_SECONDS if cfg.uses_ollama() else CLOUD_IDLE_TIMEOUT_SECONDS
    messages: list[dict[str, Any]] = []
    checkpoint_text = format_checkpoint_status()
    final_status = "✅ Finished"

    for attempt in range(2):
        ctx = mp.get_context("spawn")
        event_q = ctx.Queue()
        proc = ctx.Process(
            target=crew_process_worker,
            args=(asdict(cfg), req_text, resume_mode, event_q),
            daemon=True,
        )
        ACTIVE_PROC["proc"] = proc
        proc.start()

        last_status = "Starting process..."
        last_event_ts = time.monotonic()
        consecutive_fails = 0
        failover_to_gemini = False

        try:
            while True:
                try:
                    kind, payload = event_q.get(timeout=2.0)
                    last_event_ts = time.monotonic()

                    if kind == "done":
                        break
                    elif kind == "checkpoint":
                        checkpoint_text = payload
                    elif kind == "status":
                        last_status = payload
                    elif kind == "llm_ok":
                        consecutive_fails = 0
                    elif kind == "step_start":
                        _start_trace_step(messages, payload)
                    elif kind == "step_done":
                        _finish_trace_step(messages, payload)
                    elif kind == "log":
                        _append_trace_log(messages, payload)
                    elif kind == "fail":
                        consecutive_fails += 1

                        is_openrouter_429 = (
                            auto_fallback_gemini
                            and bool(cfg.gemini_api_key.strip())
                            and _has_openrouter_role(cfg)
                            and attempt == 0
                            and (
                                "429" in payload
                                or "free-models-per-day" in payload
                                or "openrouter" in payload.lower()
                            )
                        )
                        if is_openrouter_429:
                            _close_pending_steps(messages, reason="Rate-limited, failing over")
                            _append_trace_log(
                                messages,
                                f"⚡ **OpenRouter rate-limited (429).** "
                                f"Auto-switching OpenRouter roles to `{fallback_gemini_model}` and resuming...",
                            )
                            last_status = "⚡ Switching OpenRouter roles to Gemini..."
                            proc.terminate()
                            _swap_openrouter_to_gemini(cfg, fallback_gemini_model)
                            if resume_mode == "fresh":
                                resume_mode = "resume"
                            failover_to_gemini = True
                            yield (
                                checkpoint_text,
                                last_status,
                                _snapshot_messages(messages),
                                gr.update(),
                                "",
                                gr.update(),
                            )
                            break

                        last_status = (
                            f"⚠️ API Error ({consecutive_fails}/{MAX_CONSECUTIVE_LLM_FAILS}): {payload}"
                        )
                        if consecutive_fails >= MAX_CONSECUTIVE_LLM_FAILS:
                            _close_pending_steps(messages, reason="Auto-stopped")
                            _append_trace_log(
                                messages,
                                f"🛑 **AUTO-STOPPED:** {MAX_CONSECUTIVE_LLM_FAILS} consecutive LLM errors. "
                                "Completed stages are saved — click **Resume Remaining Stages** or "
                                "**Run Next Stage Only** once the provider recovers.",
                            )
                            proc.terminate()
                            final_status = "🛑 Auto-stopped (provider error streak) — safe to resume"
                            break

                    yield (
                        checkpoint_text,
                        f"⏳ {last_status}",
                        _snapshot_messages(messages),
                        gr.update(),
                        "",
                        gr.update(),
                    )

                except queue.Empty:
                    if not proc.is_alive():
                        final_status = "🛑 Process stopped — safe to resume"
                        break
                    elapsed = int(time.monotonic() - last_event_ts)
                    if elapsed >= idle_cap:
                        _close_pending_steps(messages, reason=f"Idle > {idle_cap}s")
                        _append_trace_log(
                            messages,
                            f"🛑 **AUTO-STOPPED:** No progress for {idle_cap}s. "
                            "Completed stages are saved — click **Resume Remaining Stages** or **Run Next Stage Only**.",
                        )
                        proc.terminate()
                        final_status = f"🛑 Auto-stopped (idle > {idle_cap}s) — safe to resume"
                        break
                    yield (
                        checkpoint_text,
                        f"⏳ {last_status} ({elapsed}s / {idle_cap}s idle cap)",
                        _snapshot_messages(messages),
                        gr.update(),
                        "",
                        gr.update(),
                    )
        finally:
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=3)
            ACTIVE_PROC["proc"] = None

        if not failover_to_gemini:
            break

    _close_pending_steps(messages, reason="Finished")
    files = _list_artifact_names()
    first = "spec.md" if "spec.md" in files else (files[0] if files else None)
    yield (
        format_checkpoint_status(),
        final_status,
        _snapshot_messages(messages),
        gr.update(choices=files, value=first),
        _read_artifact(first) if first else "",
        _build_browser_snapshot(req_text, process_choice, messages),
    )


def build_demo() -> gr.Blocks:
    default_mgr = os.getenv("MANAGER_MODEL", "gemini/gemini-3.1-flash-lite")
    default_arch = os.getenv("ARCHITECT_MODEL", default_mgr)
    default_code = os.getenv("CODE_MODEL", "openrouter/recursive/flint-v1.1:free")
    default_backend = os.getenv("BACKEND_MODEL", default_code)
    default_frontend = os.getenv("FRONTEND_MODEL", default_code)
    default_qa = os.getenv("TESTER_MODEL", default_mgr)

    with gr.Blocks(title="Broke Dev Crew") as demo:
        saved_state = gr.BrowserState(
            default_value={},
            storage_key="broke_dev_crew_state_v1",
            secret="broke-dev-crew-local-ui",
        )

        gr.HTML(
            """
            <div class="header-banner">
              <h1>Broke Dev Crew</h1>
              <p>4-Agent CrewAI Engineering Squad — BYOK Paid Models, Free-Tier APIs, or Local Ollama.</p>
              <div class="badge-row">Hierarchical or Sequential &nbsp;|&nbsp; Dynamic Per-Role Model Routing &nbsp;|&nbsp; Gradio 6 Output</div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("1. Mission & Routing"):
                checkpoint_box = gr.Textbox(
                    label="Stage Checkpoint Progress (saved in sandbox/_checkpoint.json)",
                    value=format_checkpoint_status(),
                    interactive=False,
                )
                preset_dd = gr.Dropdown(
                    choices=list(PRESETS.keys()),
                    label="Load Example Requirements (Easy → Complex)",
                    value=None,
                )
                req_box = gr.Textbox(
                    label="Project Requirements",
                    lines=5,
                    value=list(PRESETS.values())[0],
                )
                preset_dd.change(lambda k: PRESETS.get(k, ""), inputs=preset_dd, outputs=req_box)

                with gr.Row():
                    process_choice = gr.Radio(
                        choices=PROCESS_CHOICES,
                        value=PROCESS_CHOICES[0],
                        label="CrewAI Process Mode",
                    )
                    run_mode = gr.Radio(
                        choices=[
                            "Dry-Run Mock (0 tokens)",
                            "Run Next Stage Only (1 stage/click)",
                            "Resume Remaining Stages",
                            "Fresh Full Build (clears sandbox)",
                        ],
                        value="Run Next Stage Only (1 stage/click)",
                        label="Execution Mode",
                    )

                with gr.Accordion("BYOK API Keys & Local Ollama Endpoint (blank = use .env)", open=False):
                    with gr.Row():
                        openai_key = gr.Textbox(label="OpenAI API Key", type="password", value="")
                        gemini_key = gr.Textbox(label="Gemini API Key", type="password", value="")
                        openrouter_key = gr.Textbox(label="OpenRouter API Key", type="password", value="")
                    with gr.Row():
                        ollama_base_url = gr.Textbox(
                            label="Ollama Base URL (only needed for ollama/ models)",
                            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                        )
                        max_rpm = gr.Slider(4, 30, value=10, step=1, label="Crew max_rpm")
                    auto_fallback_gemini = gr.Checkbox(
                        label="Auto-fallback OpenRouter 429 errors to Gemini (if Gemini key is configured)",
                        value=True,
                    )

                with gr.Accordion(
                    "Dynamic Per-Role Model Selector (pick a preset or type any provider/model)",
                    open=True,
                ):
                    with gr.Row():
                        quick_model = gr.Dropdown(
                            choices=DEFAULT_MODEL_CHOICES,
                            value=default_mgr,
                            allow_custom_value=True,
                            label="Quick Select (apply one model to all roles)",
                        )
                        apply_all_btn = gr.Button("Apply to All Roles")

                    with gr.Row():
                        manager_model = gr.Dropdown(
                            choices=DEFAULT_MODEL_CHOICES,
                            value=default_mgr,
                            allow_custom_value=True,
                            label="Engineering Manager Model (active in Hierarchical mode)",
                        )
                        architect_model = gr.Dropdown(
                            choices=DEFAULT_MODEL_CHOICES,
                            value=default_arch,
                            allow_custom_value=True,
                            label="Technical Architect Model (spec.md)",
                        )
                    with gr.Row():
                        backend_model = gr.Dropdown(
                            choices=DEFAULT_MODEL_CHOICES,
                            value=default_backend,
                            allow_custom_value=True,
                            label="Backend Engineer Model (stdlib .py)",
                        )
                        frontend_model = gr.Dropdown(
                            choices=DEFAULT_MODEL_CHOICES,
                            value=default_frontend,
                            allow_custom_value=True,
                            label="Frontend Engineer Model (Gradio 6 app.py)",
                        )
                        tester_model = gr.Dropdown(
                            choices=DEFAULT_MODEL_CHOICES,
                            value=default_qa,
                            allow_custom_value=True,
                            label="Test Engineer Model (test_backend.py)",
                        )

                apply_all_btn.click(
                    fn=_apply_model_to_all,
                    inputs=[quick_model],
                    outputs=[manager_model, architect_model, backend_model, frontend_model, tester_model],
                )
                process_choice.change(
                    fn=_toggle_manager_input,
                    inputs=[process_choice],
                    outputs=[manager_model],
                )

                with gr.Row():
                    run_btn = gr.Button("Kickoff / Resume", variant="primary")
                    stop_btn = gr.Button("Stop Crew", variant="stop")
                    reset_btn = gr.Button("Clear Sandbox & Reset")

                status_box = gr.Textbox(label="Live Status", value="Idle", interactive=False)
                trace_box = gr.Chatbot(
                    label="Live Execution Trace (collapsible steps with timing)",
                    height=460,
                    autoscroll=True,
                )

            with gr.Tab("2. Sandbox Artifacts"):
                with gr.Row():
                    artifact_dd = gr.Dropdown(
                        choices=_list_artifact_names(),
                        label="Generated File in sandbox/",
                    )
                    refresh_btn = gr.Button("Refresh Files")
                    zip_btn = gr.Button("Export sandbox.zip")
                zip_out = gr.File(label="Download Bundle")
                artifact_view = gr.Code(label="File Preview", lines=22)

                artifact_dd.change(_read_artifact, inputs=artifact_dd, outputs=artifact_view)
                refresh_btn.click(
                    lambda: gr.update(choices=_list_artifact_names()),
                    outputs=artifact_dd,
                )
                zip_btn.click(_export_sandbox_zip, outputs=zip_out)

            with gr.Tab("3. Run Generated App"):
                gr.Markdown(
                    """
                    To inspect the generated Gradio 6 app safely outside the crew process, run:
                    ```bash
                    uv run python sandbox/app.py
                    ```
                    To re-run the generated unit tests manually:
                    ```bash
                    uv run python -m unittest discover -s sandbox -p "test_*.py" -v
                    ```
                    """
                )

        run_btn.click(
            fn=run_crew_ui,
            inputs=[
                req_box,
                process_choice,
                run_mode,
                openai_key,
                gemini_key,
                openrouter_key,
                ollama_base_url,
                manager_model,
                architect_model,
                backend_model,
                frontend_model,
                tester_model,
                auto_fallback_gemini,
                max_rpm,
            ],
            outputs=[
                checkpoint_box,
                status_box,
                trace_box,
                artifact_dd,
                artifact_view,
                saved_state,
            ],
        )
        stop_btn.click(fn=stop_active_crew, outputs=status_box)
        reset_btn.click(
            fn=reset_sandbox_ui,
            inputs=[saved_state],
            outputs=[
                checkpoint_box,
                status_box,
                trace_box,
                artifact_dd,
                artifact_view,
                saved_state,
            ],
        )

        demo.load(
            fn=_restore_from_browser,
            inputs=[saved_state],
            outputs=[
                checkpoint_box,
                artifact_dd,
                req_box,
                process_choice,
                manager_model,
                trace_box,
            ],
        )

    return demo


LAUNCH_KWARGS = {
    "theme": gr.themes.Soft(
        primary_hue=gr.themes.Color(
            c50="#eef8fd", c100="#d5effa", c200="#aee0f5", c300="#7cccef",
            c400="#4ab4e5", c500="#209dd7", c600="#1980b3", c700="#156791",
            c800="#135578", c900="#124764", c950="#0c2e42",
        ),
        secondary_hue=gr.themes.Color(
            c50="#f8f2fb", c100="#efe1f6", c200="#dfc5ec", c300="#c69add",
            c400="#a56bc7", c500="#753991", c600="#622d7b", c700="#502465",
            c800="#431f54", c900="#391c47", c950="#230e2e",
        ),
        neutral_hue="slate",
    ),
    "css": CUSTOM_CSS,
    "footer_links": ["gradio"],
}

if __name__ == "__main__":
    build_demo().launch(**LAUNCH_KWARGS)