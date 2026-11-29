from __future__ import annotations

try:
    from .avatar_generated import (
        AVATAR_EXPRESSIONS,
        AVATAR_UI_CSS,
        RESEARCH_NOTICE,
        avatar_reset,
        avatar_response_stream,
        create_avatar_demo,
        format_system_error,
        invoke_avatar_turn,
        prepare_turn_input,
        render_avatar,
    )
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "The original Gradio avatar source has not been exported yet. "
        "Run notebooks/02_Export_V23_Source_From_Kaggle.ipynb and add "
        "src/avatar_generated.py to this repository."
    ) from exc

__all__ = [
    "AVATAR_EXPRESSIONS", "AVATAR_UI_CSS", "RESEARCH_NOTICE",
    "avatar_reset", "avatar_response_stream", "create_avatar_demo",
    "format_system_error", "invoke_avatar_turn", "prepare_turn_input",
    "render_avatar",
]
