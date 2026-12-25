## Scope Review

*   **Task Management (CRUD):** APPROVED. Essential for tracking what to work on.
*   **Pomodoro Timer (25m focus):** APPROVED. Core functionality.
*   **Daily Focus Summary:** APPROVED. Simple aggregation of session logs.
*   **User Authentication/Multi-user:** CUT. Violates "single-user local" constraint.
*   **Cloud Sync/Database (SQLAlchemy/Postgres):** CUT. Bloat. Use local JSON file for persistence.
*   **Notifications/Desktop Alerts:** CUT. Out of scope for a Gradio-based MVP; adds unnecessary OS-level complexity.
*   **Analytics/Charts:** SIMPLIFIED. Replace with a simple text-based summary of total minutes.

## Final Locked Requirements

1.  **Data Persistence:** Store tasks and session logs in `data.json` using standard `json` library.
2.  **Task State:** Tasks have `id`, `title`, `status` (pending/completed).
3.  **Timer:** A 25-minute countdown timer that logs completion to `data.json` upon finish.
4.  **Summary:** Display total focus minutes for the current calendar day.
5.  **Interface:** Single-page Gradio layout with a Task List, Timer controls, and Summary panel.

## Backend Design

**File: `engine.py`**

```python
class TaskManager:
    def __init__(self, filepath: str): ...
    def add_task(self, title: str) -> None: ...
    def get_tasks(self) -> list[dict]: ...
    def complete_task(self, task_id: int) -> None: ...
    def log_session(self, duration_minutes: int) -> None: ...
    def get_daily_summary(self) -> int: ...
```

## Frontend Design

**File: `app.py`**

```python
# Gradio 6 Contract
def build_demo() -> gr.Blocks:
    """Constructs the UI layout."""
    ...

LAUNCH_KWARGS = {
    "theme": "default",
    "css": ".timer-box { font-size: 2em; }",
    "js": None,
    "head": "<title>Pomodoro MVP</title>",
    "footer_links": None
}

# Entry point for _validate.py
if __name__ == "__main__":
    demo = build_demo()
    demo.launch(**LAUNCH_KWARGS)
```

## Test Plan

**File: `test_engine.py`**

1.  **Test Persistence:** Verify `add_task` creates an entry in `data.json` and `get_tasks` retrieves it correctly.
2.  **Test Timer Logic:** Verify `log_session` increments the daily total correctly when called multiple times.
3.  **Test Edge Case (Empty State):** Verify `get_daily_summary` returns 0 when no sessions exist.
4.  **Test Edge Case (Task Completion):** Verify `complete_task` updates the status flag without deleting the record.
5.  **Test UI Integration:** Verify `build_demo` returns a `gr.Blocks` object and `LAUNCH_KWARGS` contains required keys.