# 🎀 SpecuLite
**An interactive speculative decoding playground for LLM inference**

## Overview
An LLM normally writes one token per forward pass. Speculative decoding lets a small
**draft** model guess several tokens, and a larger **target** model checks them all in a
single pass. SpecuLite runs both methods side by side and shows every decision.

## How it works
```mermaid
flowchart LR
  P[Prompt] --> D[Draft: propose k tokens]
  D --> V[Target: verify in one pass]
  V --> A[Keep matching prefix + 1 target token]
  A --> R[Roll back KV caches]
  R --> D
```
Example: the draft proposes `the cat sat on`. The target agrees with `the cat` but would
write `is` instead of `sat`. We keep `the cat is`, mark `sat` rejected and `on` discarded.

Because this uses greedy decoding, the output matches normal greedy decoding (apart from
rare floating-point differences). The speed changes, not the answer.

## Features
- Normal vs. speculative comparison with warm-up and averaged trials
- Token-level accept/reject visualizer from a hand-written verification loop
- KV caching in both methods for a fair comparison
- Selectable target model and draft length `k`
- Throughput chart, CSV experiment history and download

## Quick start (VS Code)
Needs Python 3.10+. Open the `SpecuLite` folder, then open a terminal.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python tests/smoke_test.py     # offline logic check
streamlit run app.py
```
Open http://localhost:8501. The first run downloads the models (internet needed).
To use F5, select the venv interpreter and install the Python Debugger extension.

## Project structure
| Path | Purpose |
|---|---|
| `app.py` | Streamlit interface and benchmarking |
| `models/model_loader.py` | Loads tokenizer and models |
| `src/normal_generation.py` | Baseline greedy decoding |
| `src/speculative_generation.py` | Draft, verify, roll back |
| `src/performance_metrics.py` | Timing and throughput |
| `visualization/token_visualizer.py` | Coloured token chips |
| `tests/smoke_test.py` | Confirms both methods agree |

## Metrics
| Metric | Formula |
|---|---|
| Speedup | normal time / speculative time |
| Acceptance rate | accepted draft tokens / proposed draft tokens |
| Throughput | new tokens / seconds |

## When is it actually faster?
Not always. DistilGPT-2 (about 82M parameters) is close in size to GPT-2 (about 124M),
so drafting costs nearly as much as it saves, especially on CPU. A larger target such as
`gpt2-large`, a GPU, or predictable text gives better chances. Report measured numbers only.

## Suggested experiments
1. Fix the prompt and vary `k` from 1 to 10.
2. Compare factual, repetitive and creative prompts.
3. Compare the three target models on the same hardware.

## Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the venv and reinstall requirements |
| PowerShell blocks activation | `Set-ExecutionPolicy -Scope Process Bypass` |
| Model download fails | Check internet access to huggingface.co |
| Out of memory | Choose the `gpt2` target |

## Limitations and future work
GPT-2 models are for demonstration and can write inaccurate or repetitive text. Only greedy
decoding is supported. Next: speculative sampling, more model pairs, batch benchmarks.

## Interview questions
- **Why can verification be one pass?** A transformer returns predictions for every position at once.
- **Why roll back the cache?** It may hold keys and values for rejected tokens.
- **Why does acceptance matter?** More accepted tokens means fewer expensive target passes.
