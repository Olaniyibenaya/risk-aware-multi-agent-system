from __future__ import annotations

from functools import lru_cache
from .config import OLLAMA_BASE_URL, OLLAMA_CHAT_URL, OLLAMA_MODEL


def _load_generated_core():
    try:
        from . import v23_backend_generated as core
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The exact V2.3 backend source has not been exported yet. "
            "Run notebooks/02_Export_V23_Source_From_Kaggle.ipynb using "
            "the original MSc_V23_Interactive_2D_Avatar_Kaggle.ipynb, "
            "then add src/v23_backend_generated.py to this repository."
        ) from exc

    # The original notebook uses these module globals in its Ollama request
    # functions. Override only the endpoint/model configuration, not the graph.
    core.OLLAMA_BASE = OLLAMA_BASE_URL
    core.OLLAMA_URL = OLLAMA_CHAT_URL
    core.MODEL_NAME = OLLAMA_MODEL

    payload = getattr(core, "payload", None)
    if isinstance(payload, dict):
        payload["model"] = OLLAMA_MODEL

    return core


@lru_cache(maxsize=1)
def get_graph():
    core = _load_generated_core()
    existing = getattr(core, "graph_v23", None)
    if existing is not None and callable(getattr(existing, "invoke", None)):
        return existing

    builder = getattr(core, "build_graph_v23", None)
    if not callable(builder):
        raise RuntimeError(
            "Generated V2.3 source does not expose build_graph_v23(). "
            "Re-run the exporter against the clean V2.3 notebook."
        )
    graph = builder()
    if not callable(getattr(graph, "invoke", None)):
        raise RuntimeError("build_graph_v23() did not return an invokable graph.")
    return graph


def make_initial_state(message: str, history=None, risk_history=None):
    core = _load_generated_core()
    factory = getattr(core, "make_initial_state", None)
    if not callable(factory):
        raise RuntimeError("Generated V2.3 source is missing make_initial_state().")
    return factory(message, history=history, risk_history=risk_history)
