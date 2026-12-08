from pathlib import Path
from urllib.parse import quote

import gradio as gr

from brain import answer

HERE = Path(__file__).parent
# Gradio paints the page with this color after your CSS, so the picture has to
# be the value of that color. The path is absolute so it still works if the
# app is not started from the studyai folder.
BACKGROUND = "/gradio_api/file=" + quote(
    (HERE / "GatorBackground.png").resolve().as_posix(), safe="/"
)
PAGE_BACKGROUND = f"url('{BACKGROUND}') center / cover no-repeat fixed"


def chat(message, history):
    yield from answer(message, history)

theme = gr.themes.Default(primary_hue="indigo", neutral_hue="slate").set(
    body_background_fill=PAGE_BACKGROUND,
    body_background_fill_dark=PAGE_BACKGROUND,
)

gr.ChatInterface(
    chat,
    title="StudyAI for CSC603/803",
    description=(
        "Your study partner for Generative AI. Ask questions, get concepts "
        "explained, review a topic, or have me quiz you."
    ),
    examples=[
        "Explain how transformers work in simple terms",
        "Quiz me on the topics we covered",
        "Summarize the key ideas about RAG",
        "What's the difference between fine-tuning and prompting?",
    ],
).launch(
    theme=theme,
    allowed_paths=[str(HERE)],
    css="""
    .column:has(h1) {
        background: var(--block-background-fill) !important;
        border: 1px solid var(--border-color-primary);
        border-radius: var(--radius-lg);
        gap: 0 !important;
        overflow: hidden;
        padding: 0.85rem 1rem 0.75rem !important;
    }
    .column:has(h1) .column {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
    }
    .column:has(h1) .block,
    .column:has(h1) .gr-group,
    .column:has(h1) .wrap,
    .column:has(h1) .input-container,
    .column:has(h1) textarea,
    .column:has(h1) .form,
    .column:has(h1) .styler {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    .column:has(h1) .bubble-wrap {
        background: color-mix(in srgb, var(--block-background-fill) 68%, black) !important;
        border: none !important;
        box-shadow: none !important;
    }
    .column:has(h1) h1 {
        text-align: center;
        margin: 0 0 0.25rem 0 !important;
    }
    .column:has(h1) > .block:not(.flex) .prose,
    .column:has(h1) > .block:not(.flex) .md {
        text-align: center;
    }
    .column:has(h1) .bubble-wrap .prose,
    .column:has(h1) .bubble-wrap .md {
        text-align: left;
    }
    .column:has(h1) label.float {
        display: none !important;
    }
    """,
    head=f"""
    <style>
      html, body {{
        background: {PAGE_BACKGROUND} !important;
      }}
    </style>
    """,
)