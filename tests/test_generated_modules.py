from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "src" / "v23_backend_generated.py"
AVATAR = ROOT / "src" / "avatar_generated.py"


@pytest.mark.skipif(not CORE.exists(), reason="Run the Kaggle source exporter first.")
def test_generated_backend_has_expected_entrypoints():
    import importlib.util
    spec = importlib.util.spec_from_file_location("generated_core", CORE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(getattr(module, "make_initial_state", None))
    assert callable(getattr(module, "build_graph_v23", None))


@pytest.mark.skipif(not AVATAR.exists(), reason="Run the Kaggle source exporter first.")
def test_generated_avatar_has_expected_entrypoints():
    import importlib.util
    spec = importlib.util.spec_from_file_location("generated_avatar", AVATAR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(getattr(module, "render_avatar", None))
    assert callable(getattr(module, "create_avatar_demo", None))
