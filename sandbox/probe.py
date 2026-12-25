import gradio as gr, inspect
print(gr.__version__)
print(inspect.signature(gr.Timer.__init__))
