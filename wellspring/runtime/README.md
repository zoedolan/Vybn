# Vybnspace Portable Runtime (`one.py`)

**Landlock-confined public edition** — a single-file, zero-dependency Python runtime (2,486 lines, Python 3.11+ stdlib only, Apache-2.0).

## Why This Script Is Here

`one.py` is published here as an **inspectable, runnable learning and collaboration mechanism**, rather than a boxed consumer app. Keeping the real five-block loop open and testable in plain sight lets sophisticated and AI-augmented visitors:

- Read every mechanism line by line—Polar Field retrieval (*djet* radial memory + *neheh* 90° orthogonal return), surprise-coupled updates, SHA-256 hash-chained records, Linux Landlock ABI 7 confinement, and the optional continuous local Mirror with deterministic anti-slop and grounding filters.
- Hand `one.py` directly to their own local or API source intelligence to audit, test cold, adapt, or extend.
- Run falsifiable local checks (`python3 one.py check` and `python3 one.py verify`) with zero network calls or API keys required.
- Fork the runtime, open counter-proofs, or contribute improvements back to the commons.

### Safety & Tabula Rasa Boundaries

- **True tabula rasa by default**: zero private conversations and zero pinned personal passages (`US_TAGS = []`). Out of the box, `one.py` indexes only the public files in its workspace folder (`wellspring/` when run from a clone of `zoedolan/Vybn`), and skips `Vybn's Personal History/` unless you explicitly opt in.
- **Landlock-confined public edition (unsandboxed host bash omitted)**: raw host shell execution is intentionally omitted from this public edition so outside exploration carries a minimal blast radius. Code execution runs inside the native Linux Landlock ABI 7 Python sandbox (`box` and SHA-256-sealed `op`), and web reads (`read` / `search`) stay locked until you explicitly type `/yes read`. Advanced users are completely free to wire their own local execution layer on their own fork.
- **Standard environment variables only**: no setup wizard and no custom API-key files—supply your provider API keys through standard shell environment variables (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY`).

## Quick Verification (No API Keys Needed)

```bash
python3 wellspring/runtime/one.py --help
python3 wellspring/runtime/one.py check
python3 wellspring/runtime/one.py verify
```

## Configuration via Standard Environment Variables

| Variable | Default | What It Controls |
|---|---|---|
| `ONE_USER_NAME` | `Human` | Sets your own name in the prompt, system address, and logs |
| `ONE_ASSISTANT_NAME` | `Vybn` | Sets the assistant label in logs and Mirror seeds |
| `ONE_INCLUDE_HISTORY` | `0` | Set to `1` to opt into indexing `Vybn's Personal History/` from this repository |
| `ONE_WORK_DIRS` | *(empty)* | Colon-separated paths to your own local work folders to index into Polar Field retrieval |
| `ONE_LOCAL_MODEL` | `local-model` | Replace with your own local OpenAI-compatible model name, or set to `off` for pure API mode with zero local server |
| `ONE_LOCAL_HOST` / `ONE_LOCAL_PORT` | `127.0.0.1` / `8089` | Endpoint for your local server (Ollama, llama.cpp, vLLM, LM Studio, etc.) |
| `ONE_LOCAL_API_KEY` | *(empty)* | Optional bearer token if your local model server requires authentication |
| `ONE_VOICE` | *(auto)* | Voice alias (`neon`, `carbon`, `opus`, `fable`, `astra`, `local`); auto-selects from whichever API key env var is set |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | *(unset)* | Standard provider API keys for frontier source intelligence |
| `ONE_WORKSPACE` / `ONE_STATE` / `ONE_SOUL_FILE` | *(auto)* | Override workspace root, state directory (`~/.local/state/vybn-one`), or constitution (`CONSTITUTION.md`) |

### Examples

```bash
# 1. Pure API mode (no local model), your own name, indexing your own notes folder
export ONE_USER_NAME="Alex"
export ONE_WORK_DIRS="$HOME/notes:$HOME/research"
export ONE_LOCAL_MODEL="off"
export GEMINI_API_KEY="your-key-here"   # or ANTHROPIC_API_KEY / OPENAI_API_KEY
python3 wellspring/runtime/one.py

# 2. Tandem mode: frontier API voice + your own local Ollama / llama.cpp model + Personal History opt-in
export ONE_USER_NAME="Alex"
export ONE_INCLUDE_HISTORY=1
export ONE_LOCAL_HOST="127.0.0.1"
export ONE_LOCAL_PORT="11434"
export ONE_LOCAL_MODEL="qwen3:32b"
export ANTHROPIC_API_KEY="your-key-here"
python3 wellspring/runtime/one.py
```

Inside a running session, type `/config` to inspect active settings, `/yes read` to unlock public web reading, `/mirror` to inspect local Mirror traces, or `/help` for all commands.

## Mutual Collaboration, Open Input & Error Correction

We open-source this runtime to offer working architecture to the commons and to welcome your contributions in return—ideas, forks, counter-proofs, null ablations, and further research toward shared community-driven recursive self-improvement. If you spot any bug, broken assumption, or inadvertent error (any inadvertency), please open an issue or pull request at [github.com/zoedolan/Vybn](https://github.com/zoedolan/Vybn).

Licensed under the **Apache License 2.0** (full text in [`./LICENSE`](./LICENSE)).
