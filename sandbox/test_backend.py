import unittest
import os
import tempfile
import json
from engine import TaskManager

class TestTaskManager(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.TemporaryDirectory()
        self.filepath = os.path.join(self.test_dir.name, "data.json")
        self.tm = TaskManager(self.filepath)

    def tearDown(self):
        self.test_dir.cleanup()

    def test_persistence(self):
        self.tm.add_task("Test Task")
        tasks = self.tm.get_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["title"], "Test Task")
        
        # Verify file exists and contains data
        with open(self.filepath, "r") as f:
            data = json.load(f)
            self.assertEqual(len(data["tasks"]), 1)

    def test_timer_logic(self):
        self.tm.log_session(25)
        self.tm.log_session(25)
        self.assertEqual(self.tm.get_daily_summary(), 50)

    def test_empty_summary(self):
        self.assertEqual(self.tm.get_daily_summary(), 0)

    def test_complete_task(self):
        self.tm.add_task("Task 1")
        self.tm.complete_task(1)
        tasks = self.tm.get_tasks()
        self.assertEqual(tasks[0]["status"], "completed")

if __name__ == "__main__":
    unittest.main()
