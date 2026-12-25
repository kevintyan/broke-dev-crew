from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from crewai.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SANDBOX_DIR = (PROJECT_ROOT / "sandbox").resolve()
SANDBOX_DIR.mkdir(parents=True, exist_ok=True)

SENSITIVE_ENV_FRAGMENTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH")
MAX_OUTPUT_CHARS = 4000
EXEC_TIMEOUT_SECONDS = 15


def _safe_sandbox_path(filename: str) -> Path:
    """Resolve a flat filename strictly inside SANDBOX_DIR (no subdirectories or traversal)."""
    cleaned = filename.strip().removeprefix("sandbox/").removeprefix("./")
    if "/" in cleaned or "\\" in cleaned or cleaned in ("", ".", ".."):
        raise ValueError(
            f"Invalid filename '{filename}'. All files must be flat inside sandbox/ with no subdirectories."
        )
    target = (SANDBOX_DIR / cleaned).resolve()
    if not target.is_relative_to(SANDBOX_DIR):
        raise ValueError(f"Path escape blocked: '{filename}'")
    return target


def _sanitized_env() -> dict[str, str]:
    """Strip API keys and secrets before executing LLM-generated Python."""
    return {
        k: v
        for k, v in os.environ.items()
        if not any(frag in k.upper() for frag in SENSITIVE_ENV_FRAGMENTS)
    }


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


@tool("list_sandbox_files")
def list_sandbox_files() -> str:
    """List all files currently in the flat sandbox directory."""
    files = sorted(
        p.name for p in SANDBOX_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"
    )
    return "\n".join(files) if files else "(sandbox is empty)"


@tool("read_sandbox_file")
def read_sandbox_file(filename: str) -> str:
    """Read a text file from the flat sandbox directory."""
    try:
        path = _safe_sandbox_path(filename)
        if not path.exists():
            return f"ERROR: File '{filename}' does not exist in sandbox/."
        return _truncate(path.read_text(encoding="utf-8"), limit=12000)
    except Exception as exc:
        return f"ERROR: {exc}"


def _auto_validate_gradio_app() -> str:
    """Run an instant build_demo() + LAUNCH_KWARGS check in a sanitized subprocess."""
    if os.getenv("ENABLE_SANDBOX_EXEC", "true").lower() != "true":
        return ""
    check_code = (
        "import inspect, gradio as gr, app; "
        "demo = app.build_demo(); "
        "assert isinstance(demo, gr.Blocks), 'build_demo() must return gr.Blocks'; "
        "sig = inspect.signature(gr.Blocks.launch); "
        "bad = [k for k in getattr(app, 'LAUNCH_KWARGS', {}) if k not in sig.parameters]; "
        "assert not bad, f'Invalid LAUNCH_KWARGS keys: {bad}'; "
        "print('VALIDATION_OK')"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", check_code],
            cwd=str(SANDBOX_DIR),
            env=_sanitized_env(),
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT_SECONDS,
        )
        if proc.returncode == 0 and "VALIDATION_OK" in proc.stdout:
            (SANDBOX_DIR / "_validate.py").write_text(
                "import inspect, gradio as gr, app\n"
                "demo = app.build_demo()\n"
                "assert isinstance(demo, gr.Blocks), 'build_demo() must return gr.Blocks'\n"
                "sig = inspect.signature(gr.Blocks.launch)\n"
                "bad = [k for k in getattr(app, 'LAUNCH_KWARGS', {}) if k not in sig.parameters]\n"
                "assert not bad, f'Invalid LAUNCH_KWARGS keys: {bad}'\n"
                "print('VALIDATION_OK')\n",
                encoding="utf-8",
            )
            return "\nAUTO-VALIDATION: PASSED (app.py verified and _validate.py created). You are DONE—return your final answer now."
        err = _truncate(proc.stderr or proc.stdout or "(no output)", limit=1500)
        return f"\nAUTO-VALIDATION: FAILED (fix these errors immediately before finishing):\n{err}"
    except subprocess.TimeoutExpired:
        return "\nAUTO-VALIDATION: FAILED (timed out — make sure app.py does NOT call .launch() at import time)."


@tool("write_sandbox_file")
def write_sandbox_file(filename: str, content: str) -> str:
    """Write or overwrite a file in the flat sandbox directory."""
    try:
        path = _safe_sandbox_path(filename)
        path.write_text(content, encoding="utf-8")
        msg = f"OK: Wrote {len(content)} chars to sandbox/{path.name}"
        if path.name == "app.py":
            msg += _auto_validate_gradio_app()
        return msg
    except Exception as exc:
        return f"ERROR: {exc}"


@tool("run_python")
def run_python(script_name: str, extra_args: str | None = "") -> str:
    """Run a Python script inside sandbox/ with a 15s timeout and stripped secret env vars."""
    if os.getenv("ENABLE_SANDBOX_EXEC", "true").lower() != "true":
        return (
            "DISABLED: Python execution is disabled (ENABLE_SANDBOX_EXEC=false). "
            "Skipping execution for safety."
        )

    try:
        path = _safe_sandbox_path(script_name)
        if not path.exists():
            return f"ERROR: Script '{script_name}' not found in sandbox/."
        if path.suffix != ".py":
            return "ERROR: Only .py files can be executed."

        cmd = [sys.executable, path.name]
        if (extra_args or "").strip():
            cmd.extend((extra_args or "").strip().split())

        proc = subprocess.run(
            cmd,
            cwd=str(SANDBOX_DIR),
            env=_sanitized_env(),
            capture_output=True,
            text=True,
            timeout=EXEC_TIMEOUT_SECONDS,
        )
        return (
            f"EXIT_CODE: {proc.returncode}\n"
            f"STDOUT:\n{_truncate(proc.stdout or '(empty)')}\n"
            f"STDERR:\n{_truncate(proc.stderr or '(empty)')}"
        )
    except subprocess.TimeoutExpired:
        return (
            f"ERROR: Timed out after {EXEC_TIMEOUT_SECONDS}s. "
            "Make sure the script does not call .launch() or block on input()."
        )
    except Exception as exc:
        return f"ERROR: {exc}"


def clear_sandbox() -> None:
    """Remove generated files from sandbox/ before a fresh run."""
    for p in SANDBOX_DIR.iterdir():
        if p.is_file() and p.name != ".gitkeep":
            p.unlink(missing_ok=True)