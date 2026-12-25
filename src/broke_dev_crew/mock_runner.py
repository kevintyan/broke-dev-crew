from __future__ import annotations

import time
from typing import Callable

from broke_dev_crew.tools.sandbox_tools import SANDBOX_DIR, clear_sandbox


def run_mock_pipeline(requirements: str, on_log: Callable[[str], None]) -> str:
    clear_sandbox()
    steps = [
        ("Engineering Manager", "Delegating scope review & architecture to Technical Architect..."),
        ("Technical Architect", "Cutting bloated features and writing flat-directory spec to sandbox/spec.md..."),
        ("Backend Engineer", "Implementing stdlib backend.py and running smoke check..."),
        ("Frontend Engineer", "Building Gradio 6 app.py and passing _validate.py..."),
        ("Test Engineer", "Running unittest suite -> 3/3 passed. Writing sandbox/test_summary.md..."),
    ]
    for agent, msg in steps:
        on_log(f"[{agent}] {msg}")
        time.sleep(0.35)

    (SANDBOX_DIR / "spec.md").write_text(
        f"# Technical Architect Spec (Dry Run)\n\n"
        f"## Scope Review\n- Approved: Core MVP\n- Cut: Out-of-scope buzzwords\n\n"
        f"## Final Locked Requirements\n{requirements[:300]}\n\n"
        f"## Backend Design\n- `tracker.py`: `ExpenseTracker` class\n\n"
        f"## Frontend Design\n- `app.py`: `build_demo()` + `LAUNCH_KWARGS`\n",
        encoding="utf-8",
    )
    (SANDBOX_DIR / "test_summary.md").write_text(
        "# Test Summary (Dry Run)\nRan 3 tests in 0.002s — OK\n",
        encoding="utf-8",
    )
    return "Dry-run complete (0 API tokens spent)."