"""
app.py — Gradio UI for the IGNOU voice assistant.

Flow:
    mic recording -> transcribe_audio() -> graph.invoke() -> show answer + play speech

Run:
    pip install gradio
    export SARVAM_API_KEY="your_key"
    python3 app.py
"""

import gradio as gr

from graph import build_graph
from stt import transcribe_audio

print("Building graph (loading embedding model, ChromaDB, PYQ catalog)...")
app_graph = build_graph()
print("Ready.")


def handle_query(audio_path: str, typed_query: str, pending_state: dict):
    if audio_path:
        raw_input = transcribe_audio(audio_path)
    elif typed_query and typed_query.strip():
        raw_input = typed_query.strip()
    else:
        return "No input received.", "Please record a question or type one.", None, pending_state

    # If the assistant previously asked "which session?", treat this input
    # as the answer and combine it with the original subject query.
    if pending_state and pending_state.get("waiting_for_session"):
        query = f"{pending_state['original_query']} {raw_input}"
    else:
        query = raw_input

    result = app_graph.invoke({
        "query": query,
        "route": None,
        "retrieved_chunks": None,
        "answer": None,
        "audio_path": None,
        "needs_clarification": None,
        "available_sessions": None,
        "content_question": None,
        "resolved_paper": None,
        "paper_text": None,
        "subject_search": None,
        "subject_papers": None,
        "paper_texts": None,
    })

    if result.get("needs_clarification"):
        new_state = {"waiting_for_session": True, "original_query": raw_input}
    else:
        new_state = {}

    transcript_label = f"You asked: {raw_input}"
    return transcript_label, result["answer"], result["audio_path"], new_state


def switch_mode(mode: str):
    if mode == "Voice":
        return gr.update(visible=True, value=None), gr.update(visible=False, value="")
    else:
        return gr.update(visible=False, value=None), gr.update(visible=True, value="")


# ---------------------------------------------------------------------------
# Design tokens
#   bg-deep:      #0A0E17  near-black navy
#   glass:        rgba(255,255,255,0.05) panels w/ backdrop-blur
#   accent-warm:  #F5A24C  saffron, pulled from IGNOU's own identity, pushed warmer
#   accent-cool:  #35D0BA  teal, used sparingly for the "listening" state
#   text-primary: #F1F3F8
#   text-muted:   #8A93A6
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

:root {
    --bg-deep: #0A0E17;
    --bg-deep-2: #0F1524;
    --glass: rgba(255,255,255,0.055);
    --glass-border: rgba(255,255,255,0.09);
    --accent-warm: #F5A24C;
    --accent-warm-dim: rgba(245,162,76,0.35);
    --accent-cool: #35D0BA;
    --text-primary: #F1F3F8;
    --text-muted: #8A93A6;
}

/* Reserve scrollbar gutter so content doesn't shift horizontally
   when a taller component (recording waveform, audio player) pushes
   the page past the viewport height. */
html {
    overflow-y: scroll;
    scrollbar-gutter: stable;
}

.gradio-container {
    background:
        radial-gradient(circle at 15% 8%, rgba(245,162,76,0.10), transparent 40%),
        radial-gradient(circle at 85% 92%, rgba(53,208,186,0.09), transparent 45%),
        var(--bg-deep) !important;
    min-height: 100vh;
    font-family: 'Inter', sans-serif !important;
    max-width: 1100px !important;
    margin: 0 auto !important;
}

#app-header {
    text-align: center;
    padding: 2.5rem 1rem 0.5rem 1rem;
}

#app-header h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important;
    font-size: 2.6rem !important;
    letter-spacing: -0.02em;
    background: linear-gradient(120deg, var(--text-primary) 40%, var(--accent-warm) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.4rem !important;
}

#app-header p {
    color: var(--text-muted) !important;
    font-size: 0.98rem !important;
    max-width: 560px;
    margin: 0 auto !important;
}

.glass-panel {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}

/* Radio pills */
#mode-selector .wrap {
    background: transparent !important;
    gap: 0.5rem !important;
    justify-content: center !important;
}
#mode-selector label {
    background: var(--glass) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 999px !important;
    padding: 0.4rem 1.3rem !important;
    color: var(--text-muted) !important;
    transition: all 0.2s ease;
}
#mode-selector input:checked + span,
#mode-selector label:has(input:checked) {
    background: var(--accent-warm) !important;
    color: #1A1204 !important;
    border-color: var(--accent-warm) !important;
    font-weight: 600;
}

/* Signature element: pulsing gradient ring around the mic recorder.
   min-height reserves space for the tallest state this component
   reaches (recording waveform + trim/cancel controls, or the
   played-back clip with download/share/trim icons) so the layout
   never jumps between idle -> recording -> review. Transition makes
   any remaining size change animate smoothly instead of snapping. */
#mic-wrapper {
    position: relative;
    padding: 2rem !important;
    min-height: 260px;
    transition: min-height 0.25s ease;
}
#mic-wrapper::before {
    content: "";
    position: absolute;
    inset: -2px;
    border-radius: 20px;
    padding: 2px;
    background: linear-gradient(135deg, var(--accent-warm), var(--accent-cool));
    -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    opacity: 0.55;
    animation: pulse-ring 2.6s ease-in-out infinite;
    pointer-events: none;
}
@keyframes pulse-ring {
    0%, 100% { opacity: 0.35; }
    50% { opacity: 0.75; }
}

/* Pin the actual recorder component's height so the internal Gradio
   waveform/timer view doesn't resize its parent on state change. */
#mic-recorder {
    min-height: 220px;
    transition: min-height 0.25s ease;
}

#ask-btn {
    background: linear-gradient(120deg, var(--accent-warm), #E8873A) !important;
    border: none !important;
    color: #1A1204 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1.05rem !important;
    border-radius: 14px !important;
    padding: 0.85rem !important;
    box-shadow: 0 6px 24px var(--accent-warm-dim);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
#ask-btn:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 30px var(--accent-warm-dim);
}

#results-row .glass-panel {
    padding: 1.8rem 2rem !important;
    min-height: 220px;
    transition: min-height 0.25s ease;
}
#results-row label span {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--accent-cool) !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    font-size: 0.85rem !important;
}
#results-row textarea, #results-row input {
    background: transparent !important;
    color: var(--text-primary) !important;
    border: none !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1.25rem !important;
    line-height: 1.6 !important;
}
#results-row textarea {
    min-height: 160px !important;
}

/* Reserve height for both the empty state and the loaded/autoplay
   waveform player so the answer audio popping in doesn't shift
   the page either. */
#audio-panel {
    padding: 1.6rem 2rem !important;
    min-height: 180px;
    transition: min-height 0.25s ease;
}
#audio-panel label span {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--accent-cool) !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    font-size: 0.85rem !important;
}

footer { display: none !important; }
"""

with gr.Blocks(title="IGNOU Voice Assistant", css=CUSTOM_CSS, theme=gr.themes.Base()) as demo:
    with gr.Column(elem_id="app-header"):
        gr.Markdown("# IGNOU Voice Assistant")
        gr.Markdown(
            "Ask about admissions, question papers, or contact details. "
            "Answered only from IGNOU's own collected resources."
        )

    with gr.Column(elem_classes="glass-panel", elem_id="main-panel"):
        mode_selector = gr.Radio(
            choices=["Voice", "Text"],
            value="Voice",
            label="",
            elem_id="mode-selector",
        )

        with gr.Column(elem_id="mic-wrapper"):
            mic_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="Record your question",
                visible=True,
                elem_id="mic-recorder",
            )
        text_input = gr.Textbox(label="Type your question", placeholder="e.g. How do I apply for admission at IGNOU?", visible=False)

        mode_selector.change(
            fn=switch_mode,
            inputs=[mode_selector],
            outputs=[mic_input, text_input],
        )

        submit_btn = gr.Button("Ask", elem_id="ask-btn")

    with gr.Row(elem_id="results-row"):
        with gr.Column(elem_classes="glass-panel", scale=2):
            transcript_output = gr.Textbox(label="Transcript", interactive=False, lines=3)
        with gr.Column(elem_classes="glass-panel", scale=3):
            answer_output = gr.Textbox(label="Answer", interactive=False, lines=7)

    with gr.Column(elem_classes="glass-panel", elem_id="audio-panel"):
        audio_output = gr.Audio(label="Spoken answer", autoplay=True)

    pending_state = gr.State({})

    submit_btn.click(
        fn=handle_query,
        inputs=[mic_input, text_input, pending_state],
        outputs=[transcript_output, answer_output, audio_output, pending_state],
    )

if __name__ == "__main__":
    demo.launch()