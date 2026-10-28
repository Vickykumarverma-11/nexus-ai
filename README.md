
# Nexus AI

Nexus AI is a production-oriented enterprise AI platform for knowledge retrieval, document question answering, and agentic workflows.

## Project Goals

- Build reliable Python backend services.
- Implement retrieval-augmented generation (RAG).
- Develop tool-using AI agents and workflows.
- Add evaluation, security, testing, and observability.
- Prepare the platform for production deployment.

## Technology Stack

- Python
- FastAPI
- PostgreSQL
- SQLAlchemy and Alembic
- Qdrant
- Redis
- pytest
- Docker

## Development Setup

Requires macOS (Apple Silicon), [uv](https://docs.astral.sh/uv/) (used only to provide Python), and Python 3.13.

### First-time setup

```bash
brew install uv
uv python install 3.13
"$(uv python find 3.13)" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

> **Why not Homebrew's Python?** On macOS 26.0.1, Homebrew's `python@3.13` and
> `python@3.14` bottles link `pyexpat` against a `libexpat` symbol
> (`XML_SetAllocTrackerActivationThreshold`) that the OS does not provide. This
> breaks `xml.*`, `plistlib`, and `platform.mac_ver()`, which in turn breaks pip's
> `ensurepip`. uv's standalone CPython bundles its own expat and works correctly.

### Daily workflow

```bash
source .venv/bin/activate            # activate the environment
python -m pip install -e ".[dev]"    # install/refresh development dependencies
python -m pytest                     # run tests
ruff check .                         # lint
ruff format .                        # format
ruff format --check .                # verify formatting without changing files
nexus-ai                             # run the CLI entry point
deactivate                           # exit the environment
```

### Convenient project commands

```bash
make test          # run the test suite
make lint          # run Ruff lint checks
make format        # format the project
make format-check  # verify formatting
make check         # lint + format check + tests
make run           # run Nexus AI
```


## Status

Day 1 — Project initialization.
## Status

- Days 1–12: Foundation tasks implemented and verified.
- Day 13: Standardized development commands.