from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_gradio_is_used_not_streamlit():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    app_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8").lower()
    assert "gradio" in requirements
    assert "streamlit" not in requirements
    assert "streamlit" not in app_source


def test_hugging_face_entrypoint_exists():
    assert (ROOT / "app.py").is_file()
    assert (ROOT / "src" / "app.py").is_file()


def test_research_handoff_notebook_is_valid_json():
    import json
    notebook = json.loads((ROOT / "notebooks" / "01_MSc_Project_Research_Handoff.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 5
