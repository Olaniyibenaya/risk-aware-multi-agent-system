from __future__ import annotations

from .backend import get_graph, make_initial_state
from .avatar import AVATAR_UI_CSS, create_avatar_demo
from .config import PORT


def build_demo():
    graph = get_graph()
    demo = create_avatar_demo(
        graph_backend=graph,
        state_factory=make_initial_state,
    )
    demo.queue(default_concurrency_limit=1)
    return demo


def launch():
    demo = build_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        share=False,
        css=AVATAR_UI_CSS,
    )


if __name__ == "__main__":
    launch()
