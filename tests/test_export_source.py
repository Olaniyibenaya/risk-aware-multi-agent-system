import json
import ast
import zipfile
from tools.export_source import clean_cell_source, split_notebook_cells


def test_clean_cell_source_removes_ipython_magics():
    source = "%pip install gradio\nvalue = 3\n!echo ignored\nprint(value)"
    cleaned = clean_cell_source(source)
    assert "%pip" not in cleaned
    assert "!echo" not in cleaned
    assert "value = 3" in cleaned
    assert "print(value)" in cleaned


def test_split_notebook_cells_uses_avatar_boundary_and_skips_launch():
    notebook = {
        "cells": [
            {"cell_type": "code", "source": ["def build_graph_v23():\n", "    return None\n"]},
            {"cell_type": "markdown", "source": ["## Version 2.3 · Interactive 2D avatar frontend"]},
            {"cell_type": "code", "source": ["def render_avatar():\n", "    return '<svg></svg>'\n"]},
            {"cell_type": "code", "source": ["avatar_demo = launch_avatar_demo(share=False)"]},
        ]
    }
    backend, avatar = split_notebook_cells(notebook)
    assert any("build_graph_v23" in cell for cell in backend)
    assert any("render_avatar" in cell for cell in avatar)
    assert not any("avatar_demo = launch_avatar_demo" in cell for cell in avatar)


def test_export_project_writes_parseable_generated_modules(tmp_path):
    from tools.export_source import export_project

    notebook = {
        "cells": [
            {"cell_type": "code", "source": ["def make_initial_state(message):\n", "    return {'current_user_message': message}\n", "\n", "def build_graph_v23():\n", "    return object()\n"]},
            {"cell_type": "markdown", "source": ["## Version 2.3 · Interactive 2D avatar frontend"]},
            {"cell_type": "code", "source": ["def render_avatar():\n", "    return '<svg></svg>'\n"]},
        ]
    }
    notebook_path = tmp_path / "MSc_V23_Interactive_2D_Avatar_Kaggle.ipynb"
    notebook_path.write_text(json.dumps(notebook), encoding="utf-8")
    avatar_path = tmp_path / "MSc_V23_2D_Avatar_Gradio.py"
    avatar_path.write_text(
        "def render_avatar():\n    return '<svg></svg>'\n"
        "def create_avatar_demo():\n    return None\n",
        encoding="utf-8",
    )

    archive = export_project(notebook_path, tmp_path / "out", avatar_path)
    backend = tmp_path / "out" / "src" / "v23_backend_generated.py"
    avatar = tmp_path / "out" / "src" / "avatar_generated.py"

    assert archive.is_file()
    assert backend.is_file()
    assert avatar.is_file()
    ast.parse(backend.read_text(encoding="utf-8"))
    ast.parse(avatar.read_text(encoding="utf-8"))
    with zipfile.ZipFile(archive) as zf:
        assert "src/v23_backend_generated.py" in zf.namelist()
        assert "src/avatar_generated.py" in zf.namelist()
