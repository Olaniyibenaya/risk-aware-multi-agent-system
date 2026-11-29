# Generated source modules

This directory is populated by `notebooks/02_Export_V23_Source_From_Kaggle.ipynb`.

The exporter creates:

- `src/v23_backend_generated.py` — backend code extracted from the original clean V2.3 notebook.
- `src/avatar_generated.py` — the original Gradio avatar source.

Do not replace these with a simplified mock implementation. The app wrappers import these generated modules so that the deployed app uses the actual V2.3 graph and avatar code.
