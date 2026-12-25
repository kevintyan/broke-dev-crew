from __future__ import annotations

import os
from dotenv import load_dotenv

from broke_dev_crew.crew import RunConfig, build_crew
from broke_dev_crew.tools.sandbox_tools import clear_sandbox

DEFAULT_REQUIREMENTS = """
Build a simple personal expense & budget tracker for a single user.
- Add expenses with amount, category, and note.
- Set a monthly budget and show remaining balance + category totals.
- Export expenses to CSV.
- Also include AI cryptocurrency price predictions and multi-user OAuth login.
""".strip()


def run() -> None:
    load_dotenv()
    clear_sandbox()

    default_model = os.getenv("DEFAULT_MODEL", "gemini/gemini-3.1-flash-lite")
    code_model = os.getenv("CODE_MODEL", default_model)

    cfg = RunConfig(
        process_mode=os.getenv("CREW_PROCESS", "hierarchical"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        manager_model=os.getenv("MANAGER_MODEL", default_model),
        architect_model=os.getenv("ARCHITECT_MODEL", default_model),
        backend_model=os.getenv("BACKEND_MODEL", code_model),
        frontend_model=os.getenv("FRONTEND_MODEL", code_model),
        tester_model=os.getenv("TESTER_MODEL", default_model),
        max_rpm=int(os.getenv("CREW_MAX_RPM", "10")),
    )

    crew = build_crew(cfg)
    result = crew.kickoff(inputs={"requirements": DEFAULT_REQUIREMENTS})
    print("\n=== CREW FINISHED ===")
    print(result)


if __name__ == "__main__":
    run()