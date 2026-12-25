"""Task and Pomodoro session engine with JSON persistence."""

import json
import os
from datetime import date


class TaskManager:
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.tasks = []
        self.sessions = []
        self._load()

    # ---------- persistence helpers ----------
    def _load(self):
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return
        if isinstance(data, dict):
            self.tasks = data.get("tasks", [])
            self.sessions = data.get("sessions", [])

    def _save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump({"tasks": self.tasks, "sessions": self.sessions}, f, indent=2)

    # ---------- tasks ----------
    def add_task(self, title: str) -> None:
        task = {"id": len(self.tasks) + 1, "title": title, "status": "pending"}
        self.tasks.append(task)
        self._save()

    def get_tasks(self) -> list:
        return self.tasks

    def complete_task(self, task_id: int) -> None:
        for task in self.tasks:
            if task["id"] == task_id:
                task["status"] = "completed"
                self._save()
                return

    # ---------- sessions ----------
    def log_session(self, duration_minutes: int) -> None:
        self.sessions.append({"date": date.today().isoformat(), "duration_minutes": duration_minutes})
        self._save()

    def get_daily_summary(self) -> int:
        today = date.today().isoformat()
        return sum(s["duration_minutes"] for s in self.sessions if s.get("date") == today)
