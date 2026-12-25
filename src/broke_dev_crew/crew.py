from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml
from crewai import Agent, Crew, LLM, Process, Task

from broke_dev_crew.tools.sandbox_tools import (
    SANDBOX_DIR,
    list_sandbox_files,
    read_sandbox_file,
    run_python,
    write_sandbox_file,
)

CONFIG_DIR = Path(__file__).resolve().parent / "config"
CHECKPOINT_FILE = SANDBOX_DIR / "_checkpoint.json"
STAGE_ORDER = [
    "spec_task",
    "code_task",
    "frontend_task",
    "test_task",
]

DEFAULT_MODEL_CHOICES = [
    # Paid / BYOK (OpenAI & Gemini & OpenRouter)
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-pro",
    "openrouter/anthropic/claude-sonnet-4",
    "openrouter/deepseek/deepseek-chat",
    # Free-tier cloud
    "gemini/gemini-3.1-flash-lite",
    "openrouter/google/gemma-4-31b-it:free",
    "openrouter/recursive/flint-v1.1:free",
    # Local Ollama
    "ollama/qwen2.5:3b",
    "ollama/gemma2:2b",
    "ollama/llama3.2:3b",
]


@dataclass
class RunConfig:
    process_mode: str = "hierarchical"  # "hierarchical" or "sequential"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    openrouter_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    manager_model: str = "gemini/gemini-3.1-flash-lite"
    architect_model: str = "gemini/gemini-3.1-flash-lite"
    backend_model: str = "openrouter/recursive/flint-v1.1:free"
    frontend_model: str = "openrouter/recursive/flint-v1.1:free"
    tester_model: str = "gemini/gemini-3.1-flash-lite"
    max_rpm: int = 10
    stages_to_run: list[str] | None = None

    def model_for_role(self, role_key: str) -> str:
        return {
            "engineering_manager": self.manager_model,
            "technical_architect": self.architect_model,
            "backend_engineer": self.backend_model,
            "frontend_engineer": self.frontend_model,
            "test_engineer": self.tester_model,
        }[role_key].strip()

    def active_role_models(self, stages: list[str] | None = None) -> dict[str, str]:
        target_stages = stages or self.stages_to_run or STAGE_ORDER
        stage_to_role = {
            "spec_task": "technical_architect",
            "code_task": "backend_engineer",
            "frontend_task": "frontend_engineer",
            "test_task": "test_engineer",
        }
        roles: dict[str, str] = {}
        if self.process_mode == "hierarchical":
            roles["engineering_manager"] = self.model_for_role("engineering_manager")
        for s in target_stages:
            if s in stage_to_role:
                rk = stage_to_role[s]
                roles[rk] = self.model_for_role(rk)
        return roles

    def uses_ollama(self, stages: list[str] | None = None) -> bool:
        return any(
            m.lower().startswith("ollama/")
            for m in self.active_role_models(stages).values()
        )


def load_checkpoint() -> dict[str, Any]:
    if not CHECKPOINT_FILE.exists():
        return {"requirements": "", "completed": []}
    try:
        data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        completed = [s for s in data.get("completed", []) if s in STAGE_ORDER]
        return {"requirements": data.get("requirements", ""), "completed": completed}
    except Exception:
        return {"requirements": "", "completed": []}


def save_checkpoint(requirements: str, completed: list[str]) -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    ordered = [s for s in STAGE_ORDER if s in completed]
    payload = {"requirements": requirements, "completed": ordered}
    CHECKPOINT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def format_checkpoint_status() -> str:
    completed = set(load_checkpoint()["completed"])
    parts = [
        f"{'✅' if stage in completed else '⬜'} {stage.replace('_task', '')}"
        for stage in STAGE_ORDER
    ]
    return "  →  ".join(parts)


def _load_yaml(filename: str) -> dict[str, Any]:
    with open(CONFIG_DIR / filename, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _read_sandbox_context_snippet(filename: str, limit: int = 6000) -> str:
    path = SANDBOX_DIR / filename
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if len(text) > limit:
        text = text[:limit] + "\n...[truncated; use read_sandbox_file for full content]"
    return text


def _build_resumed_context_note(skipped_deps: list[str]) -> str:
    """Inject saved artifacts into task descriptions when upstream stages were skipped on resume."""
    if not skipped_deps:
        return ""

    blocks: list[str] = [
        "\n\n--- SAVED ARTIFACTS FROM PREVIOUSLY COMPLETED STAGES (DO NOT RE-RUN THEM) ---"
    ]
    existing = sorted(
        p.name
        for p in SANDBOX_DIR.iterdir()
        if p.is_file() and p.name not in (".gitkeep", "_checkpoint.json")
    )
    blocks.append(f"Current files in sandbox/: {', '.join(existing) if existing else '(none)'}")

    if "spec_task" in skipped_deps:
        spec = _read_sandbox_context_snippet("spec.md")
        if spec:
            blocks.append(f"\n[sandbox/spec.md]\n{spec}")

    if "code_task" in skipped_deps:
        backend_files = [
            f for f in existing
            if f.endswith(".py") and f not in ("app.py", "_validate.py") and not f.startswith("test_")
        ]
        for bf in backend_files[:2]:
            code_text = _read_sandbox_context_snippet(bf, limit=4000)
            if code_text:
                blocks.append(f"\n[sandbox/{bf}]\n```python\n{code_text}\n```")

    return "\n".join(blocks)


def _build_partial_work_note(stage: str) -> str:
    """Tell the active stage to inspect and finish/fix existing files instead of rewriting from scratch."""
    existing = sorted(
        p.name
        for p in SANDBOX_DIR.iterdir()
        if p.is_file() and p.name not in (".gitkeep", "_checkpoint.json")
    )
    if not existing:
        return ""
    if stage in ("code_task", "frontend_task", "test_task"):
        return (
            "\n\n--- EXISTING FILES ALREADY IN SANDBOX (POSSIBLE PARTIAL WORK FROM PRIOR ATTEMPT) ---\n"
            f"Files currently on disk: {', '.join(existing)}\n"
            "IMPORTANT: Before writing anything new, call list_sandbox_files and read_sandbox_file "
            "on any relevant existing file (e.g., backend .py, app.py, _validate.py, test_backend.py). "
            "If a file is already partially written or has a bug, FIX/COMPLETE it instead of rewriting "
            "working code from scratch."
        )
    return ""


def build_llm(model_spec: str, cfg: RunConfig, role_label: str = "agent") -> LLM:
    """Build a native CrewAI LLM from a 'provider/model' string (no LiteLLM required)."""
    spec = (model_spec or "").strip()
    if "/" not in spec:
        raise ValueError(
            f"Invalid model '{spec}' for {role_label}. "
            "Use a provider prefix: openai/, gemini/, openrouter/, or ollama/."
        )

    provider, slug = spec.split("/", 1)
    provider = provider.lower().strip()
    slug = slug.strip()

    if provider == "openai":
        api_key = cfg.openai_api_key.strip() or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError(f"Missing OPENAI_API_KEY for {role_label} ({spec}). Set it in the UI or .env.")
        return LLM(model=f"openai/{slug}", api_key=api_key, temperature=0.2, timeout=90)

    if provider in ("gemini", "google"):
        api_key = (
            cfg.gemini_api_key.strip()
            or os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError(f"Missing GEMINI_API_KEY for {role_label} ({spec}). Set it in the UI or .env.")
        return LLM(model=f"gemini/{slug}", api_key=api_key, temperature=0.2, timeout=90)

    if provider == "openrouter":
        api_key = cfg.openrouter_api_key.strip() or os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError(f"Missing OPENROUTER_API_KEY for {role_label} ({spec}). Set it in the UI or .env.")
        return LLM(
            model=f"openrouter/{slug}",
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            temperature=0.2,
            timeout=90,
        )

    if provider == "ollama":
        base_url = cfg.ollama_base_url.strip() or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip()
        return LLM(
            model=f"ollama/{slug}",
            base_url=base_url,
            api_key="ollama",
            temperature=0.2,
            timeout=600,
        )

    raise ValueError(
        f"Unsupported provider '{provider}' for {role_label} ({spec}). "
        "Supported prefixes: openai/, gemini/, openrouter/, ollama/."
    )


def build_crew(
    cfg: RunConfig,
    step_callback: Callable[[Any], None] | None = None,
    task_callback: Callable[[Any], None] | None = None,
) -> Crew:
    agents_cfg = _load_yaml("agents.yaml")
    tasks_cfg = _load_yaml("tasks.yaml")

    selected_stages = [s for s in (cfg.stages_to_run or STAGE_ORDER) if s in STAGE_ORDER]
    if not selected_stages:
        raise ValueError("No stages selected to run.")

    code_tools = [list_sandbox_files, read_sandbox_file, write_sandbox_file, run_python]

    stage_meta = {
        "spec_task": ("technical_architect", [], 2),
        "code_task": ("backend_engineer", code_tools, 5),
        "frontend_task": ("frontend_engineer", code_tools, 5),
        "test_task": ("test_engineer", code_tools, 6),
    }

    # Cache identical LLM configs so shared models aren't re-instantiated unnecessarily
    llm_cache: dict[str, LLM] = {}

    def _get_llm(role_key: str) -> LLM:
        spec = cfg.model_for_role(role_key)
        if spec not in llm_cache:
            llm_cache[spec] = build_llm(spec, cfg, role_label=role_key)
        return llm_cache[spec]

    stage_owners: dict[str, Agent] = {}
    for stage in selected_stages:
        role_key, tools, max_iter = stage_meta[stage]
        stage_owners[stage] = Agent(
            **agents_cfg[role_key],
            llm=_get_llm(role_key),
            tools=tools,
            allow_delegation=False,
            max_iter=max_iter,
            verbose=True,
        )

    active_workers = list(dict.fromkeys(stage_owners[s] for s in selected_stages))
    is_hierarchical = cfg.process_mode.lower().strip() == "hierarchical"

    created_tasks: dict[str, Task] = {}
    tasks: list[Task] = []

    for stage in selected_stages:
        raw = tasks_cfg[stage]
        dep_names: list[str] = raw.get("context", []) or []
        in_run_context = [created_tasks[d] for d in dep_names if d in created_tasks]
        skipped_deps = [d for d in dep_names if d not in created_tasks]

        description = (
            raw["description"]
            + _build_resumed_context_note(skipped_deps)
            + _build_partial_work_note(stage)
        )
        task_kwargs: dict[str, Any] = {
            "name": stage,
            "description": description,
            "expected_output": raw["expected_output"],
        }
        if not is_hierarchical:
            task_kwargs["agent"] = stage_owners[stage]
        if in_run_context:
            task_kwargs["context"] = in_run_context
        if raw.get("output_file"):
            task_kwargs["output_file"] = raw["output_file"]

        task_obj = Task(**task_kwargs)
        created_tasks[stage] = task_obj
        tasks.append(task_obj)

    crew_kwargs: dict[str, Any] = {
        "agents": active_workers,
        "tasks": tasks,
        "process": Process.hierarchical if is_hierarchical else Process.sequential,
        "max_rpm": cfg.max_rpm,
        "planning": False,
        "verbose": True,
        "step_callback": step_callback,
        "task_callback": task_callback,
    }

    if is_hierarchical:
        crew_kwargs["manager_agent"] = Agent(
            **agents_cfg["engineering_manager"],
            llm=_get_llm("engineering_manager"),
            allow_delegation=True,
            max_iter=6,
            verbose=True,
        )

    return Crew(**crew_kwargs)