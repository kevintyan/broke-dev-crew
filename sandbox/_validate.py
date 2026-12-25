import inspect, gradio as gr, app
demo = app.build_demo()
assert isinstance(demo, gr.Blocks), 'build_demo() must return gr.Blocks'
sig = inspect.signature(gr.Blocks.launch)
bad = [k for k in getattr(app, 'LAUNCH_KWARGS', {}) if k not in sig.parameters]
assert not bad, f'Invalid LAUNCH_KWARGS keys: {bad}'
print('VALIDATION_OK')
