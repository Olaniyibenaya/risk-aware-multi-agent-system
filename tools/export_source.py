from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any


AVATAR_HEADING = "interactive 2d avatar frontend"
NOTEBOOK_NAME = "MSc_V23_Interactive_2D_Avatar_Kaggle.ipynb"
AVATAR_SOURCE_NAME = "MSc_V23_2D_Avatar_Gradio.py"


def _cell_source(cell: dict[str, Any]) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def clean_cell_source(source: str) -> str:
    """Remove IPython-only commands while preserving ordinary Python source."""
    kept = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%%", "%pip", "%load_ext", "%matplotlib", "!")):
            continue
        if "get_ipython().run_line_magic" in line or "get_ipython().system" in line:
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _is_code(cell: dict[str, Any]) -> bool:
    return cell.get("cell_type") == "code"


def _skip_backend_cell(source: str) -> bool:
    # These are optional notebook setup/regression drivers, not backend definitions.
    return any(token in source for token in (
        "RUN_OLLAMA_SETUP",
        "RUN_LIVE_REGRESSION",
        "nvidia-smi",
    ))


def _skip_avatar_cell(source: str) -> bool:
    # Do not launch a Gradio server while importing the generated module.
    return (
        "avatar_demo = launch_avatar_demo" in source
        or "SHARE_AVATAR_DEMO" in source
        or "launch_avatar_demo(share=" in source
    )


def split_notebook_cells(notebook: dict[str, Any]) -> tuple[list[str], list[str]]:
    cells = notebook.get("cells", [])
    boundary = None
    for index, cell in enumerate(cells):
        if cell.get("cell_type") == "markdown":
            text = _cell_source(cell).lower()
            if AVATAR_HEADING in text:
                boundary = index
                break
    if boundary is None:
        raise ValueError(
            "Could not find the 'Version 2.3 · Interactive 2D avatar frontend' "
            "section in the supplied notebook. Use the clean V2.3 rebuild notebook."
        )

    backend_cells = []
    for cell in cells[:boundary]:
        if not _is_code(cell):
            continue
        raw = _cell_source(cell)
        if _skip_backend_cell(raw):
            continue
        cleaned = clean_cell_source(raw)
        if cleaned:
            backend_cells.append(cleaned)

    avatar_cells = []
    for cell in cells[boundary + 1:]:
        if not _is_code(cell):
            continue
        raw = _cell_source(cell)
        if _skip_avatar_cell(raw):
            continue
        cleaned = clean_cell_source(raw)
        if cleaned:
            avatar_cells.append(cleaned)

    return backend_cells, avatar_cells


def _module_text(title: str, cells: list[str]) -> str:
    header = (
        "\"\"\"Generated source from the user's supplied MSc V2.3 research files. "
        'Do not hand-edit this generated file; re-run the exporter instead."""\n'
        "from __future__ import annotations\n\n"
        f"# {title}\n"
        "# Research prototype only; not clinical software.\n\n"
    )
    body = "\n\n# ---------------------------------------------------------------------\n\n".join(cells)
    return header + body.rstrip() + "\n"


def export_project(
    notebook_path: str | Path,
    output_dir: str | Path,
    avatar_source_path: str | Path | None = None,
) -> Path:
    notebook_path = Path(notebook_path)
    output_dir = Path(output_dir)
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Source notebook not found: {notebook_path}")

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    backend_cells, avatar_cells = split_notebook_cells(notebook)

    backend_text = _module_text("V2.3 LangGraph backend", backend_cells)

    avatar_path = Path(avatar_source_path) if avatar_source_path else None
    if avatar_path and avatar_path.is_file():
        avatar_text = avatar_path.read_text(encoding="utf-8")
        # Preserve the separate original .py file exactly, apart from a module header.
        avatar_text = (
            '"""Original Gradio 2D avatar frontend from the supplied MSc source file."""\n'
            + avatar_text
        )
    else:
        if not avatar_cells:
            raise ValueError("No Gradio avatar code cells were found after the notebook section heading.")
        avatar_text = _module_text("Original Gradio 2D avatar frontend", avatar_cells)

    # Parse both outputs before writing. This catches accidental notebook magics
    # and malformed extraction rather than producing a broken deployment package.
    ast.parse(backend_text, filename="v23_backend_generated.py")
    ast.parse(avatar_text, filename="avatar_generated.py")

    src_dir = output_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    backend_out = src_dir / "v23_backend_generated.py"
    avatar_out = src_dir / "avatar_generated.py"
    backend_out.write_text(backend_text, encoding="utf-8")
    avatar_out.write_text(avatar_text, encoding="utf-8")

    report = {
        "source_notebook": notebook_path.name,
        "avatar_source": avatar_path.name if avatar_path and avatar_path.is_file() else "extracted from notebook",
        "backend_code_cells": len(backend_cells),
        "avatar_code_cells": len(avatar_cells),
        "backend_sha256": hashlib.sha256(backend_out.read_bytes()).hexdigest(),
        "avatar_sha256": hashlib.sha256(avatar_out.read_bytes()).hexdigest(),
        "notes": [
            "This is source extraction, not model execution.",
            "The Ollama service and qwen3:4b model must be available at runtime.",
            "Run automated tests and a fictional end-to-end check before public deployment.",
        ],
    }
    report_out = output_dir / "SOURCE_EXPORT_REPORT.json"
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    zip_path = output_dir / "MSc_V23_Generated_Source.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(backend_out, "src/v23_backend_generated.py")
        zf.write(avatar_out, "src/avatar_generated.py")
        zf.write(report_out, "SOURCE_EXPORT_REPORT.json")

    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export exact V2.3 and Gradio source modules from the original notebook.")
    parser.add_argument("--notebook", required=True, help="Path to MSc_V23_Interactive_2D_Avatar_Kaggle.ipynb")
    parser.add_argument("--avatar-source", default=None, help="Optional path to MSc_V23_2D_Avatar_Gradio.py")
    parser.add_argument("--output", default=".", help="Repository root/output directory")
    args = parser.parse_args()
    result = export_project(args.notebook, args.output, args.avatar_source)
    print(f"Generated source archive: {result}")


if __name__ == "__main__":
    main()
