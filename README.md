# Nexus AI

**A Multi-Tenant AI Knowledge Retrieval Platform**

Nexus AI is a Python-based knowledge retrieval backend that enables organizations to upload documents, perform semantic searches, and ask context-grounded questions using Retrieval-Augmented Generation (RAG).

## Key Features

- Document upload, extraction, chunking, and ingestion.
- Semantic search using vector embeddings.
- RAG-based question answering with source attribution.
- PostgreSQL with pgvector for document and vector storage.
- Ollama integration for local embeddings and LLM generation.
- Multi-tenant access control and organization-level data isolation.
- Keycloak authentication using JWT RS256 and JWKS.
- Background document deletion and recovery workers.
- Document lifecycle management.
- Retrieval evaluation using precision, recall, and F1 score.
- Automated tests for APIs, services, authentication, and database operations.

## Architecture

```text
                  Client
                    |
                    v
               FastAPI API
                    |
          Authentication Layer
             (Keycloak/JWT)
                    |
                    v
             Application Layer
                    |
          +---------+---------+
          |                   |
          v                   v
   Document Services     RAG Services
          |                   |
          v                   v
   Text Extraction       Retrieval
   Chunking              Service
   Embeddings                |
          |                  v
          |              PostgreSQL
          |              + pgvector
          |                  |
          +------------------+
                             |
                             v
                       Ollama LLM
                             |
                             v
                    Answer + Sources
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Backend | FastAPI |
| Database | PostgreSQL |
| Vector Search | pgvector |
| ORM | SQLAlchemy |
| Migrations | Alembic |
| Embeddings | Ollama |
| LLM Generation | Ollama |
| Authentication | Keycloak, JWT RS256 |
| Storage | Local filesystem |
| Testing | pytest |
| Code Quality | Ruff |
| Infrastructure | Docker |

## Project Structure

```text
nexus-ai/
├── alembic/                  # Database migrations
├── src/nexus_ai/
│   ├── api/                  # API routes and dependencies
│   ├── db/                   # Database and repositories
│   ├── services/             # Business and AI services
│   ├── application.py        # Application composition
│   ├── settings.py           # Configuration
│   └── main.py               # Application entry point
├── tests/                    # Automated tests
├── Dockerfile
├── docker-compose.nexus.yml
├── docker-compose.keycloak.yml
├── alembic.ini
├── pyproject.toml
└── README.md
```

## Local Development Setup

### Requirements

- Python 3.13
- Docker
- PostgreSQL with pgvector
- Ollama
- uv

### Python environment

```bash
brew install uv
uv python install 3.13
uv sync --dev
source .venv/bin/activate
```

### Configuration

```bash
cp .env.example .env
```

Review the environment variables in `.env` and configure your local database and Ollama settings.

### Local AI models

Install Ollama and pull the models:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

Ensure Ollama is running and accessible at the configured URL.

### Run the application

```bash
uv run uvicorn nexus_ai.main:app --reload
```

API documentation:

```text
http://localhost:8000/docs
```

Use the Docker Compose files in the repository for the local infrastructure setup.

## Testing

Run the automated test suite:

```bash
uv run pytest -q
```

Lint:

```bash
uv run ruff check .
```

Formatting verification:

```bash
uv run ruff format --check .
```

## Current Verification

- 487 tests passed in the latest test run.
- 11 PostgreSQL integration tests were skipped because `NEXUS_TEST_DATABASE_URL` was not configured in that run.
- Ruff lint checks passed.
- Ruff formatting checks passed.
- Local API, Keycloak, and Ollama HTTP health checks returned 200.

## Engineering Focus

The project focuses on:

- Multi-tenant authorization and data isolation.
- Reliable document ingestion pipelines.
- Semantic retrieval and RAG architecture.
- Background processing and deletion recovery.
- Authentication and API security.
- Automated testing and maintainable backend architecture.

---

**Status:** Local implementation and integration verification completed.
