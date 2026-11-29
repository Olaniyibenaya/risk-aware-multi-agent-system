---
title: MSc Risk-Aware Well-Being Check-In
sdk: gradio
app_file: app.py
---

# Risk-Aware, Self-Correcting Multi-Agent Well-Being Check-In

**Version 2.3 research demonstrator — Gradio animated 2D avatar, LangGraph, Qwen3:4B and Ollama.**

This repository organises the MSc research implementation. It is a research prototype, not a therapist, diagnostic system, crisis service, or clinically validated decision-support tool.

## Important: generate the exact source modules before launch

The original V2.3 backend is a multi-cell Kaggle implementation with a substantial graph and helper-function dependency chain. To avoid silently replacing it with an approximate rewrite, this starter repository includes an exporter notebook.

1. Add the original files to a Kaggle notebook as input data:
   - `MSc_V23_Interactive_2D_Avatar_Kaggle.ipynb` (the clean V2.3 rebuild notebook)
   - `MSc_V23_2D_Avatar_Gradio.py` (the original Gradio avatar source)
2. Open and run `notebooks/02_Export_V23_Source_From_Kaggle.ipynb`.
3. The exporter writes these generated files into `src/`:
   - `v23_backend_generated.py`
   - `avatar_generated.py`
4. Download the export ZIP from Kaggle, extract it into this repository, and upload the two generated Python files to GitHub.
5. Install dependencies and run the app.

The generated modules are taken from the supplied source files. The exporter removes notebook-only installation and launch cells, but does not rewrite the graph's functions.

## Project structure

```text
.
├── app.py
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── requirements-notebook.txt
├── notebooks/
│   ├── 01_MSc_Project_Research_Handoff.ipynb
│   └── 02_Export_V23_Source_From_Kaggle.ipynb
├── src/
│   ├── app.py
│   ├── avatar.py
│   ├── backend.py
│   └── generated/
│       └── README.md
├── tests/
└── tools/
    └── export_source.py
```

## What the system does

At a high level, the prototype processes a message with conversation context, performs linguistic and emotion analysis, estimates possible safety concerns, conditionally reassesses, records a review/correction proposal, selects a response strategy and avatar expression, and generates a response.

```mermaid
flowchart TD
    A[User message + session state] --> B[Conversation history]
    B --> C[Linguistic analysis]
    C --> D[Qwen emotion analysis]
    D --> E[Contextual information]
    E --> F[Initial risk assessment]
    F --> G[Contextual risk consistency]
    G --> H[Confidence and evidence]
    H --> I[Previous assessment]
    I --> J{Reassessment needed?}
    J -->|Yes| K[Emotion reassessment]
    J -->|No| L[Risk review audit]
    K --> L
    L --> M[Risk proposal audit]
    M --> N[Correction decision]
    N --> O[Response strategy]
    O --> P[Avatar expression]
    P --> Q[Final and conversational response]
```

This is a simplified representation of the documented V2.3 workflow, not a validated clinical pathway.

## Evidence and interpretation

The uploaded research handoff records a 120-input single-message audit and a separate 40-turn two-turn development replay. In that saved audit:

| Run | System | Planned | Saved | Missing | Median latency |
|---|---|---:|---:|---:|---:|
| 120 single-message inputs | Qwen baseline | 120 | 120 | 0 | 4.434 s |
| 120 single-message inputs | V2.3 | 120 | 112 | 8 | 24.372 s |
| 20 conversations / 40 turns | Qwen baseline | 40 | 38 | 2 | 3.208 s |
| 20 conversations / 40 turns | V2.3 | 40 | 40 | 0 | 22.449 s |

The same handoff reports 101 V2.3 fallback rows in the 120-input audit. These results are **unscored**; the reference labels were provisional and independent review was pending in that saved audit. A saved output is not proof of a correct output. Do not claim accuracy, clinical effectiveness, or clinical safety from these counts.

A separate thesis-methodology snapshot describes 119 retained CounselChat questions (one truncated case excluded) plus 20 scripted two-turn conversations, totalling 139 conversations and 159 turns, with 477 attempts across three configurations. These are distinct evidence snapshots and must not be merged with the earlier 120-input coverage table.

V3R is a separate later research candidate. Its five-turn fictional smoke demonstration and 17 deterministic software-rule checks are not V2.3 benchmark results and do not establish model accuracy or clinical safety.

## Local run

Python 3.11+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

The application requires a reachable Ollama service with the `qwen3:4b` model available.

```bash
ollama pull qwen3:4b
ollama serve
```

In another terminal:

```bash
python app.py
```

By default, the backend uses `http://127.0.0.1:11434`. To use a separately hosted Ollama service, set `OLLAMA_BASE_URL` to its base URL and `OLLAMA_MODEL` if needed. Do not commit endpoint credentials or secrets.

## Hugging Face Spaces deployment

GitHub stores the source; it does not run a Python Gradio application by itself. For a live demo, deploy this repository as a Gradio Space.

**Important:** a Space cannot reach your laptop's `127.0.0.1`. Set `OLLAMA_BASE_URL` as a Space secret to a securely hosted Ollama endpoint that has `qwen3:4b` available. Do not expose an unauthenticated model endpoint to the public internet.

## Research and privacy safeguards

- Use fictional test messages only.
- Do not upload real client or participant conversations, identifiable records, API keys, tokens, or private credentials.
- Review dataset licences before redistribution.
- Keep the repository private until the source and all notebook outputs have been checked for sensitive content.
- The avatar's expression is a presentation cue, not a medical judgement.
- If a component fails, the application must report a technical failure rather than present a fabricated assessment.
- This prototype must not be used for emergency decisions or autonomous mental-health support.

## Tests

After the generated modules have been added:

```bash
pip install -r requirements-dev.txt
pytest -q
```

Some integration tests are intentionally skipped until the exact source-export step has produced the generated modules.
