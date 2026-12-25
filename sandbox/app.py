"""Gradio UI for the Pomodoro MVP."""

import gradio as gr
from engine import TaskManager

def build_demo() -> gr.Blocks:
    manager = TaskManager("data.json")

    def refresh_tasks():
        tasks = manager.get_tasks()
        return "\n".join([f"{t['id']}: {t['title']} [{t['status']}]" for t in tasks])

    def add_task_action(title):
        if title:
            manager.add_task(title)
        return "", refresh_tasks()

    def complete_task_action(task_id):
        try:
            manager.complete_task(int(task_id))
        except:
            pass
        return refresh_tasks()

    def get_summary():
        return str(manager.get_daily_summary())

    with gr.Blocks(elem_id="main-container") as demo:
        gr.Markdown("# 🍅 Pomodoro Focus", elem_classes="header")
        
        with gr.Row():
            with gr.Column():
                task_input = gr.Textbox(label="New Task", placeholder="Enter task title...")
                add_btn = gr.Button("Add Task", elem_classes="btn-gold")
                task_display = gr.Textbox(label="Tasks", value=refresh_tasks(), interactive=False)
                complete_id = gr.Number(label="Task ID to Complete", precision=0)
                complete_btn = gr.Button("Complete Task", elem_classes="btn-blue")
            
            with gr.Column():
                timer_display = gr.Markdown("## 25:00", elem_classes="timer-box")
                start_btn = gr.Button("Start Timer", elem_classes="btn-purple")
                summary_display = gr.Textbox(label="Daily Focus (Minutes)", value=get_summary(), interactive=False)

        add_btn.click(add_task_action, task_input, [task_input, task_display])
        complete_btn.click(complete_task_action, complete_id, task_display)
        start_btn.click(lambda: manager.log_session(25) or get_summary(), None, summary_display)

    return demo

LAUNCH_KWARGS = {
    "theme": "default",
    "css": """
        #main-container { max-width: 800px; margin: auto; padding: 20px; }
        .header { color: #753991; text-align: center; }
        .timer-box { font-size: 3em; text-align: center; color: #209dd7; }
        .btn-gold { background: #ecad0a !important; color: white !important; }
        .btn-blue { background: #209dd7 !important; color: white !important; }
        .btn-purple { background: #753991 !important; color: white !important; }
    """,
    "head": "<title>Pomodoro MVP</title>",
}

if __name__ == "__main__":
    demo = build_demo()
    demo.launch(**LAUNCH_KWARGS)
