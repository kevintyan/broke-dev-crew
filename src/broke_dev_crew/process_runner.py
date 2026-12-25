from __future__ import annotations

import multiprocessing as mp
import time
import traceback
from collections import defaultdict, deque
from typing import Any

from crewai.events import (
    AgentExecutionStartedEvent,
    LLMCallCompletedEvent,
    LLMCallFailedEvent,
    LLMCallStartedEvent,
    ToolUsageFinishedEvent,
    ToolUsageStartedEvent,
    crewai_event_bus,
)

from broke_dev_crew.crew import (
    STAGE_ORDER,
    RunConfig,
    build_crew,
    format_checkpoint_status,
    load_checkpoint,
    save_checkpoint,
)
from broke_dev_crew.tools.sandbox_tools import SANDBOX_DIR, clear_sandbox


def _stage_deliverable_exists(stage_name: str) -> tuple[bool, str]:
    if stage_name == "spec_task":
        p = SANDBOX_DIR / "spec.md"
        return (p.exists() and p.stat().st_size > 20), "sandbox/spec.md"
    if stage_name == "code_task":
        backend_files = [
            p.name
            for p in SANDBOX_DIR.glob("*.py")
            if p.name != "app.py"
            and not p.name.startswith("_")
            and not p.name.startswith("test_")
            and p.stat().st_size > 50
        ]
        return bool(backend_files), "at least one backend .py module (not _*.py or app.py)"
    if stage_name == "frontend_task":
        p = SANDBOX_DIR / "app.py"
        return (p.exists() and p.stat().st_size > 50), "sandbox/app.py"
    if stage_name == "test_task":
        p = SANDBOX_DIR / "test_backend.py"
        return (p.exists() and p.stat().st_size > 50), "sandbox/test_backend.py"
    return True, ""


def crew_process_worker(
    cfg_dict: dict[str, Any],
    requirements: str,
    resume_mode: str,
    event_q: mp.Queue,
) -> None:
    """Top-level multiprocessing target (required for macOS spawn)."""
    consecutive_failures = 0
    run_start = time.monotonic()
    llm_starts: deque[tuple[str, float]] = deque()
    tool_starts: dict[str, deque[tuple[str, float]]] = defaultdict(deque)
    step_seq = 0

    def next_id(prefix: str) -> str:
        nonlocal step_seq
        step_seq += 1
        return f"{prefix}-{step_seq}"

    def emit(kind: str, payload: Any) -> None:
        event_q.put((kind, payload))

    try:
        if resume_mode == "fresh":
            clear_sandbox()
            completed: list[str] = []
            stages_to_run = list(STAGE_ORDER)
        else:
            checkpoint = load_checkpoint()
            completed = list(checkpoint["completed"])
            remaining = [s for s in STAGE_ORDER if s not in completed]
            if not remaining:
                emit("checkpoint", format_checkpoint_status())
                emit(
                    "log",
                    "All 4 stages are already completed in sandbox/. "
                    "Switch to 'Fresh Full Build' or click 'Clear Sandbox & Reset' to start over.",
                )
                return
            stages_to_run = [remaining[0]] if resume_mode == "next_stage" else remaining

        cfg = RunConfig(**cfg_dict)
        cfg.stages_to_run = stages_to_run

        role_map = ", ".join(
            f"{role}={model}"
            for role, model in cfg.active_role_models(stages_to_run).items()
        )
        emit("checkpoint", format_checkpoint_status())
        emit(
            "log",
            f"**Process:** `{cfg.process_mode.upper()}` | **Mode:** `{resume_mode}` | "
            f"**Queued:** `{', '.join(stages_to_run)}`\n"
            f"**Models:** `{role_map}` | `max_rpm={cfg.max_rpm}`",
        )

        stage_cursor = 0

        def on_task_done(task_output: Any) -> None:
            nonlocal stage_cursor
            stage_name = getattr(task_output, "name", None)
            if stage_name not in STAGE_ORDER and stage_cursor < len(stages_to_run):
                stage_name = stages_to_run[stage_cursor]
            stage_cursor += 1

            if stage_name in STAGE_ORDER and stage_name not in completed:
                ok, expected = _stage_deliverable_exists(stage_name)
                if not ok:
                    emit(
                        "log",
                        f"⚠️ **Checkpoint NOT Saved:** `{stage_name}` finished without producing {expected}.",
                    )
                    return
                completed.append(stage_name)
                save_checkpoint(requirements, completed)
                emit("checkpoint", format_checkpoint_status())
                elapsed_total = round(time.monotonic() - run_start, 2)
                emit("log", f"✅ **Checkpoint Saved:** `{stage_name}` ({elapsed_total}s total)")

        with crewai_event_bus.scoped_handlers():

            @crewai_event_bus.on(AgentExecutionStartedEvent)
            def _on_agent(_source: Any, event: Any) -> None:
                role = getattr(getattr(event, "agent", None), "role", "Agent")
                emit("status", f"Agent working: {role}")
                emit("log", f"🤖 **Agent Started:** {role}")

            @crewai_event_bus.on(LLMCallStartedEvent)
            def _on_llm_start(_source: Any, event: Any) -> None:
                model = str(getattr(event, "model", "LLM"))
                step_id = next_id("llm")
                llm_starts.append((step_id, time.monotonic()))
                emit("status", f"Waiting on {model}...")
                emit(
                    "step_start",
                    {
                        "id": step_id,
                        "title": f"🧠 Thinking ({model})",
                        "content": "Waiting for model response...",
                    },
                )

            @crewai_event_bus.on(LLMCallCompletedEvent)
            def _on_llm_ok(_source: Any, event: Any) -> None:
                nonlocal consecutive_failures
                consecutive_failures = 0
                model = str(getattr(event, "model", "LLM"))
                step_id, started = llm_starts.popleft() if llm_starts else (next_id("llm"), time.monotonic())
                dur = round(time.monotonic() - started, 2)
                emit("llm_ok", "")
                emit(
                    "step_done",
                    {
                        "id": step_id,
                        "title": f"🧠 Model responded ({model})",
                        "content": f"Completed in {dur}s.",
                        "duration": dur,
                    },
                )

            @crewai_event_bus.on(LLMCallFailedEvent)
            def _on_llm_fail(_source: Any, event: Any) -> None:
                nonlocal consecutive_failures
                consecutive_failures += 1
                err = str(getattr(event, "error", event))[:240]
                if llm_starts:
                    step_id, started = llm_starts.popleft()
                    dur = round(time.monotonic() - started, 2)
                    emit(
                        "step_done",
                        {
                            "id": step_id,
                            "title": f"⚠️ LLM Error #{consecutive_failures}",
                            "content": err,
                            "duration": dur,
                        },
                    )
                emit("fail", f"[LLM Error #{consecutive_failures}] {err}")

            @crewai_event_bus.on(ToolUsageStartedEvent)
            def _on_tool(_source: Any, event: Any) -> None:
                tool_name = str(getattr(event, "tool_name", "tool"))
                step_id = next_id("tool")
                tool_starts[tool_name].append((step_id, time.monotonic()))
                emit("status", f"Running tool: {tool_name}")
                emit(
                    "step_start",
                    {
                        "id": step_id,
                        "title": f"🔧 Running tool: {tool_name}",
                        "content": "Executing...",
                    },
                )

            @crewai_event_bus.on(ToolUsageFinishedEvent)
            def _on_tool_done(_source: Any, event: Any) -> None:
                tool_name = str(getattr(event, "tool_name", "tool"))
                out = str(getattr(event, "output", ""))[:320].strip()
                if tool_starts[tool_name]:
                    step_id, started = tool_starts[tool_name].popleft()
                else:
                    step_id, started = next_id("tool"), time.monotonic()
                dur = round(time.monotonic() - started, 2)
                emit(
                    "step_done",
                    {
                        "id": step_id,
                        "title": f"🔧 Tool: {tool_name}",
                        "content": f"```\n{out}\n```" if out else "(no output)",
                        "duration": dur,
                    },
                )

            crew = build_crew(cfg, task_callback=on_task_done)
            result = crew.kickoff(inputs={"requirements": requirements})
            total = round(time.monotonic() - run_start, 2)
            emit("log", f"### Stage Run Finished ({total}s)\n{str(result)[:1200]}")

    except Exception as exc:
        emit("log", f"❌ **ERROR:** `{exc}`\n```text\n{traceback.format_exc()}\n```")
    finally:
        emit("done", "")