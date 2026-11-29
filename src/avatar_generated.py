# =============================================================================
# Version 2.3 — Animated 2D avatar interface (Kaggle/Gradio)
# Uses the EXISTING graph_v23 and make_initial_state. Does not change the backend.
# Research/demo only. Do not use as a clinical or emergency service.
# =============================================================================
import copy
import html
import time
import traceback
from typing import Any
import gradio as gr

AVATAR_EXPRESSIONS = {
    "warm", "attentive", "gentle_concern", "understanding", "calm_serious", "neutral"
}

RESEARCH_NOTICE = (
    "**Research prototype — not a therapist, diagnosis, crisis line or emergency service.** "
    "Use fictional test conversations; do not enter personal or confidential information. "
    "If anyone may be in immediate danger, seek urgent local in-person help or contact emergency services."
)

EXPRESSION_STYLES = {
    "warm": {
        "brows": "M132 149 Q148 140 163 149 M197 149 Q212 140 228 149",
        "mouth": "M154 228 Q180 249 206 228",
        "color": "#e9a8a3", "caption": "Warm & welcoming",
    },
    "attentive": {
        "brows": "M132 148 Q148 144 163 148 M197 148 Q212 144 228 148",
        "mouth": "M163 230 Q180 237 197 230",
        "color": "#a2b9ee", "caption": "Listening carefully",
    },
    "gentle_concern": {
        "brows": "M130 149 Q148 139 162 153 M198 153 Q212 139 230 149",
        "mouth": "M163 236 Q180 227 197 236",
        "color": "#d7b2e6", "caption": "Gently concerned",
    },
    "understanding": {
        "brows": "M132 149 Q148 143 163 150 M197 150 Q212 143 228 149",
        "mouth": "M158 229 Q180 241 202 229",
        "color": "#b9dcbf", "caption": "Understanding",
    },
    "calm_serious": {
        "brows": "M132 148 L163 148 M197 148 L228 148",
        "mouth": "M162 232 Q180 234 198 232",
        "color": "#a9c5d9", "caption": "Calm & present",
    },
    "neutral": {
        "brows": "M132 149 Q148 146 163 149 M197 149 Q212 146 228 149",
        "mouth": "M165 231 Q180 233 195 231",
        "color": "#bcc5d1", "caption": "Ready to listen",
    },
}


def render_avatar(expression="neutral", animate_reply=False, activity="idle"):
    # SVG and CSS contain only our own whitelisted strings (no user HTML).
    style = EXPRESSION_STYLES.get(expression, EXPRESSION_STYLES["neutral"])
    accent = style["color"]
    mouth_class = "talk" if animate_reply else ""
    caption = html.escape(style["caption"])
    activity_label = {
        "idle": "Ready to listen",
        "thinking": "Reflecting on your message…",
        "speaking": "Responding…",
        "ready": "Here to listen",
        "error": "Connection unavailable",
    }.get(activity, "Ready to listen")

    return f"""
    <div class="msc-avatar-card" data-activity="{html.escape(activity)}">
      <style>
       .msc-avatar-card {{ background:linear-gradient(145deg,#f2f6ff,#f9f5ff);
         border-radius:20px;padding:20px 8px 14px;text-align:center;
         border:1px solid #e6e7f4;box-shadow:0 8px 25px #1b2d4820; }}
       .msc-avatar-card svg {{display:block;width:min(100%,350px);height:auto;margin:auto}}
       .msc-avatar-card .avatar-body {{animation:msc-breathe 3.4s ease-in-out infinite;
         transform-origin:center bottom;transform-box:fill-box}}
       .msc-avatar-card .avatar-eyes {{animation:msc-blink 5.5s infinite;
         transform-origin:center;transform-box:fill-box}}
       .msc-avatar-card .avatar-mouth.talk {{animation:msc-talk .35s ease-in-out 9 alternate;
         transform-origin:center;transform-box:fill-box}}
       .msc-avatar-chip {{display:inline-flex;align-items:center;gap:7px;
         border-radius:999px;border:1px solid #dfe3f0;background:white;
         padding:7px 14px;color:#334155;font-family:system-ui;font-size:14px}}
       .msc-avatar-card[data-activity="thinking"] .msc-avatar-dot {{animation:msc-pulse 1.2s ease-in-out infinite;}}
       .msc-avatar-dot {{display:inline-block;width:9px;height:9px;
         border-radius:50%;background:{accent};}}
       .msc-avatar-caption {{font:500 13px system-ui;color:#64748b;margin-top:9px;}}
       @keyframes msc-pulse {{0%,100% {{opacity:1}} 50% {{opacity:.25}}}}
       @keyframes msc-breathe {{0%,100% {{transform:translateY(0)}}
                              50% {{transform:translateY(-3px)}}}}
       @keyframes msc-blink {{0%,45%,48%,100% {{transform:scaleY(1)}}
                             46%,47% {{transform:scaleY(.08)}}}}
       @keyframes msc-talk {{0%,100% {{transform:scaleY(.7)}}
                            50% {{transform:scaleY(1.55)}}}}
       @media(prefers-reduced-motion:reduce) {{
         .msc-avatar-card .msc-avatar-dot, .msc-avatar-card .avatar-body,.msc-avatar-card .avatar-eyes,
         .msc-avatar-card .avatar-mouth.talk {{animation:none}}
       }}
      </style>
      <svg viewBox="0 0 360 346" role="img" aria-label="Animated friendly 2D assistant, {caption}">
       <defs>
         <linearGradient id="mscShirt" x1="0" x2="1" y1="0" y2="1">
           <stop offset="0" stop-color="#646bd2"/>
           <stop offset="1" stop-color="#444e9e"/>
         </linearGradient>
       </defs>
       <ellipse cx="180" cy="322" rx="119" ry="13" fill="#dce2f1" opacity=".65"/>
       <g class="avatar-body">
         <path d="M68 337 Q69 285 123 270 L151 260 L209 260 L237 270 Q290 286 292 337Z" fill="url(#mscShirt)"/>
         <path d="M147 267 Q181 296 213 267" fill="none" stroke="#9399ea" stroke-width="5"/>
         <path d="M153 257 L155 282 Q181 299 207 282 L208 257Z" fill="#c78f74"/>
         <circle cx="93" cy="177" r="17" fill="#e9b59a"/>
         <circle cx="267" cy="177" r="17" fill="#e9b59a"/>
         <path d="M92 159 Q85 60 151 46 Q224 15 266 83 Q281 117 268 207 L252 233 L110 232 Q91 211 92 159Z" fill="#30334e"/>
         <ellipse cx="180" cy="173" rx="87" ry="105" fill="#e9b59a"/>
         <path d="M94 148 Q79 56 167 52 Q245 38 268 129 Q250 115 237 83 Q189 127 111 122Z" fill="#30334e"/>
         <path d="M106 130 Q105 89 135 76 Q122 121 106 130Z" fill="#252940"/>
         <ellipse cx="132" cy="204" rx="17" ry="10" fill="#df8c87" opacity=".30"/>
         <ellipse cx="228" cy="204" rx="17" ry="10" fill="#df8c87" opacity=".30"/>
         <path d="{style['brows']}" fill="none" stroke="#57443e" stroke-width="5" stroke-linecap="round"/>
         <g class="avatar-eyes">
           <ellipse cx="149" cy="172" rx="14" ry="11" fill="#fffdf9"/>
           <ellipse cx="211" cy="172" rx="14" ry="11" fill="#fffdf9"/>
           <circle cx="151" cy="173" r="6" fill="#34364d"/>
           <circle cx="209" cy="173" r="6" fill="#34364d"/>
           <circle cx="153" cy="170" r="2" fill="white"/>
           <circle cx="211" cy="170" r="2" fill="white"/>
         </g>
         <path d="M181 183 L176 205 Q178 209 184 208" fill="none" stroke="#bd806a" stroke-width="3" stroke-linecap="round"/>
         <g class="avatar-mouth {mouth_class}">
           <path d="{style['mouth']}" fill="none" stroke="#8c4b53" stroke-width="5" stroke-linecap="round"/>
         </g>
       </g>
      </svg>
      <div class="msc-avatar-chip"><span class="msc-avatar-dot"></span>{caption}</div>
      <div class="msc-avatar-caption">{html.escape(activity_label)} · visual animation only · no audio</div>
    </div>"""




AVATAR_UI_CSS = r"""
.gradio-container {max-width: 1160px !important; margin-inline: auto !important;
    font-family: Inter, system-ui, -apple-system, Segoe UI, sans-serif !important;}
#avatar-hero {border-radius: 18px; padding: 20px 24px; color: white;
    background: linear-gradient(115deg,#262d68 0%,#5556a7 56%,#147e88 100%);
    box-shadow: 0 8px 23px rgba(30,46,96,.19);}
#avatar-hero h1 {font-size: 1.65rem; margin: 0; color: white; line-height:1.3;}
#avatar-hero p {color:#e3ecff; margin:8px 0 0; font-size:.93rem;}
#avatar-disclaimer {background:#fff5e5;border:1px solid #ecd7ac;
    border-radius:13px; padding:9px 14px; font-size: .88rem;}
#avatar-card {border-radius:20px; overflow:hidden;}
#avatar-chat {border-radius:16px; border:1px solid #dde4f4;}
#avatar-status {font-size:.91rem; padding:2px 0;}
"""


def _normalise_expression(value: Any) -> str:
    return value if value in AVATAR_EXPRESSIONS else "neutral"


def prepare_turn_input(message: str, previous_state: dict | None, state_factory):
    """Carry previous conversation/risk history, reset only turn-specific outputs."""
    if previous_state is None:
        initial = state_factory(message)
        if not isinstance(initial, dict):
            raise TypeError("State factory must return a dictionary")
        return initial
    if not isinstance(previous_state, dict):
        raise TypeError("Previous graph state must be a dictionary")

    state = copy.deepcopy(previous_state)
    state["current_user_message"] = message
    state["risk_review_record"] = None
    state["correction_record"] = {}
    state["response_text"] = ""
    state.pop("response_generation_status", None)
    # Never carry forward one-off manually verified overrides or approvals.
    state.pop("verified_safety_route", None)
    state.pop("approved_risk_revision", None)
    # Preserve risk_history, conversation_history and active safety history.
    return state


def invoke_avatar_turn(message: str, previous_state=None, *, graph_backend=None, state_factory=None):
    """One genuine V2.3 graph invocation; no shadow model or fabricated predictions."""
    message = (message or "").strip()
    if not message:
        raise ValueError("Enter a message before sending.")
    if len(message) > 1200:
        raise ValueError("Keep each test message within 1,200 characters.")
    if graph_backend is None:
        graph_backend = globals().get("graph_v23")
    if state_factory is None:
        state_factory = globals().get("make_initial_state")
    if graph_backend is None or not callable(getattr(graph_backend, "invoke", None)):
        raise RuntimeError("Version 2.3 graph is not loaded. Run the backend cells first.")
    if not callable(state_factory):
        raise RuntimeError("make_initial_state is unavailable. Run the backend cells first.")

    input_state = prepare_turn_input(message, previous_state, state_factory)
    result = graph_backend.invoke(input_state)
    if not isinstance(result, dict):
        raise TypeError("Version 2.3 returned an invalid state")
    reply = result.get("response_text")
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("No response was generated; no assessment can be presented.")
    # Keep the user/assistant transcript available to the contextual reply agent.
    prior_dialogue = (previous_state or {}).get("dialogue_history") or []
    if not isinstance(prior_dialogue, list):
        prior_dialogue = []
    result = copy.deepcopy(result)
    result["dialogue_history"] = (
        [v for v in prior_dialogue if isinstance(v, dict)][-8:]
        + [{"role": "user", "content": message},
           {"role": "assistant", "content": reply}]
    )[-10:]
    return result


def _research_diagnostics(result: dict, turn_index: int) -> dict:
    contextual = result.get("contextual_risk_analysis") or {}
    if not isinstance(contextual, dict):
        contextual = {}
    audit = result.get("risk_review_record") or {}
    if not isinstance(audit, dict):
        audit = {}
    return {
        "status": "partial_contextual_failure" if contextual.get("status") == "error" else "completed",
        "turn_index": turn_index,
        "expression": _normalise_expression(result.get("avatar_expression")),
        "strategy": result.get("strategy_selection"),
        "internal_risk_label_unvalidated": result.get("risk_assessment"),
        "risk_review_requested": bool(result.get("risk_review_needed")),
        "risk_review_record_status": audit.get("status"),
        "model_response_status": result.get("response_generation_status", "unknown"),
        "note": "Internal prototype signals; not clinical risk or safety scores.",
    }


def format_system_error(exc: Exception) -> str:
    """No fabricated safety/risk assessment in the case of technical failure."""
    return (
        "**System notice:** This research model could not complete the turn. "
        "No new risk assessment was completed. Check the Kaggle/Ollama runtime "
        "and try again. This prototype must not be used for emergency decisions."
    )


def avatar_response_stream(message, transcript, previous_state, *, graph_backend, state_factory):
    """Gradio generator: pending animation -> speaking -> settled expression."""
    transcript = list(transcript or [])
    message = (message or "").strip()
    if not message:
        yield (transcript, render_avatar("neutral", activity="ready"), previous_state,
               {"status": "Please enter a message."}, "", "Please enter a message to continue.")
        return
    if len(message) > 1200:
        yield (transcript, render_avatar("neutral", activity="ready"), previous_state,
               {"status": "input_too_long"}, message,
               "This message is longer than 1,200 characters.")
        return

    transcript.append({"role": "user", "content": message})
    transcript.append({"role": "assistant", "content": "*Working on your message…*"})
    yield (transcript, render_avatar("attentive", activity="thinking"), previous_state,
           {"status": "processing"}, "", "Processing with the local Version 2.3 graph…")

    try:
        result = invoke_avatar_turn(
            message, previous_state,
            graph_backend=graph_backend, state_factory=state_factory
        )
        text = result["response_text"]
        contextual = result.get("contextual_risk_analysis") or {}
        if isinstance(contextual, dict) and contextual.get("status") == "error":
            text += (
                "\n\n*Note: A contextual-analysis component failed on this turn; "
                "this output may be incomplete and is not a verified assessment.*"
            )
        transcript[-1] = {"role": "assistant", "content": text}
        expression = _normalise_expression(result.get("avatar_expression"))
        diag = _research_diagnostics(result, len(result.get("risk_history") or []))
        status = ("Partial analysis — see research diagnostics." if
                  diag["status"] != "completed" else "Response received · conversation memory retained.")
        yield (transcript, render_avatar(expression, animate_reply=True, activity="speaking"),
               result, diag, "", status)
        time.sleep(0.9)
        yield (transcript, render_avatar(expression, activity="idle"),
               result, diag, "", status)
    except Exception as exc:
        # Preserve the previous valid state; a technical failure is not a safety assessment.
        print("Avatar execution error (type only):", type(exc).__name__)
        transcript[-1] = {"role": "assistant", "content": format_system_error(exc)}
        yield (transcript, render_avatar("neutral", activity="error"), previous_state,
               {"status": "technical_error", "error_type": type(exc).__name__}, "",
               "Backend unavailable — no assessment completed.")


def avatar_reset():
    """Clear display AND per-session backend state."""
    return ([], render_avatar("neutral", activity="ready"), None,
            {"status": "new_session"}, "", "New conversation ready.")


def create_avatar_demo(graph_backend=None, state_factory=None):
    """Build frontend for already-loaded graph; no global backend mutation."""
    graph_backend = graph_backend if graph_backend is not None else globals().get("graph_v23")
    state_factory = state_factory if state_factory is not None else globals().get("make_initial_state")
    if graph_backend is None or not callable(getattr(graph_backend, "invoke", None)):
        raise RuntimeError("Load graph_v23 before creating the avatar demo.")
    if not callable(state_factory):
        raise RuntimeError("Load make_initial_state before creating the avatar demo.")

    with gr.Blocks(title="Well-Being Check-In · Animated Avatar") as demo:
        gr.HTML("""<div id="avatar-hero"><h1>Well-Being Check-In</h1>
            <p>2D animated companion · Version 2.3 multi-agent research demonstrator</p></div>""")
        gr.Markdown(RESEARCH_NOTICE, elem_id="avatar-disclaimer")
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=290):
                avatar_display = gr.HTML(render_avatar("neutral", activity="ready"), elem_id="avatar-card")
                gr.Markdown("*The expression reflects the response strategy, not a medical judgement.*")
                status_text = gr.Markdown("New conversation ready.", elem_id="avatar-status")
            with gr.Column(scale=3, min_width=355):
                chat_display = gr.Chatbot(
                    value=[], height=448, label="Conversation",
                    sanitize_html=True, allow_tags=False,
                    buttons=["copy"], elem_id="avatar-chat",
                    placeholder="Start a fictional check-in to see the avatar respond."
                )
                message_input = gr.Textbox(
                    label="Write a test message", lines=2,
                    placeholder="For example: I'm nervous about a new project, but also excited.",
                    max_length=1200
                )
                with gr.Row():
                    send_btn = gr.Button("Send message", variant="primary")
                    reset_btn = gr.Button("New conversation", variant="secondary")
        with gr.Accordion("Research diagnostics (not a diagnosis)", open=False):
            diagnostics = gr.JSON(value={"status": "new_session"}, label="Agent metadata")
        backend_memory = gr.State(value=None, time_to_live=3600)

        def reply_fn(message, transcript, session):
            yield from avatar_response_stream(
                message, transcript, session,
                graph_backend=graph_backend, state_factory=state_factory
            )

        event_kwargs = dict(
            fn=reply_fn, inputs=[message_input, chat_display, backend_memory],
            outputs=[chat_display, avatar_display, backend_memory, diagnostics,
                     message_input, status_text],
            concurrency_id="local_qwen_v23", concurrency_limit=1,
            api_visibility="private", trigger_mode="once"
        )
        send_btn.click(**event_kwargs)
        message_input.submit(**event_kwargs)
        reset_btn.click(
            fn=avatar_reset, inputs=[],
            outputs=[chat_display, avatar_display, backend_memory, diagnostics,
                     message_input, status_text],
            concurrency_id="local_qwen_v23", concurrency_limit=1,
            api_visibility="private"
        )
    return demo


def launch_avatar_demo(*, share=False, inbrowser=False):
    """Set share=True only for an intentionally public demo with fictional inputs."""
    demo = create_avatar_demo()
    demo.queue(default_concurrency_limit=1)
    demo.launch(share=share, inbrowser=inbrowser, css=AVATAR_UI_CSS,
                debug=False, prevent_thread_lock=True)
    return demo
