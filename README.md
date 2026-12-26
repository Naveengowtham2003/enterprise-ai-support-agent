# Enterprise AI Support & Operations Agent

An enterprise-oriented AI application that combines Retrieval-Augmented Generation (RAG), LangGraph agent orchestration, and Model Context Protocol (MCP) to investigate IT support requests and operational incidents.

The platform retrieves relevant knowledge-base information, generates evidence-grounded responses, investigates support tickets through MCP tools, and escalates requests when sufficient evidence is unavailable.

## Key Features

### 1. Retrieval-Augmented Generation (RAG)

- Document ingestion and text preprocessing.
- Text chunking and embedding generation.
- Vector-based knowledge retrieval using PostgreSQL and pgvector.
- Grounded answer generation with source citations.
- Evidence validation and unsupported-question handling.

### 2. Agentic AI with LangGraph

- Stateful support-agent workflow.
- Request classification and conditional routing.
- RAG-based answer generation.
- Evidence-based escalation.
- Runtime context separation from serializable workflow state.

### 3. Model Context Protocol (MCP)

- MCP server exposing support-ticket tools.
- Ticket retrieval using `get_ticket`.
- Ticket search using `search_tickets`.
- Ticket status lookup using `get_ticket_status`.
- MCP client integration through Streamable HTTP.
- Error handling for failed tool execution.

### 4. Hybrid LLM Provider Architecture

- Gemini as the primary LLM provider.
- Ollama as a configurable fallback provider.
- Provider abstraction and lifecycle management.
- Controlled fallback behavior for provider availability failures.

### 5. Persistent Workflow Checkpointing

- PostgreSQL-backed LangGraph checkpointer.
- Thread-based workflow identification.
- Persistent checkpoint infrastructure.
- Separation of application dependencies from checkpointed workflow state.

### 6. Backend API and Testing

- FastAPI REST API.
- Request validation and structured error handling.
- Authentication and ticket-management APIs.
- Automated unit and integration tests using Pytest.

## Technology Stack

| Area                | Technologies            |
| ------------------- | ----------------------- |
| Backend             | Python 3.12, FastAPI    |
| Agent orchestration | LangGraph               |
| LLM integration     | Gemini, Ollama          |
| AI architecture     | RAG, MCP                |
| Database            | PostgreSQL, pgvector    |
| ORM                 | SQLAlchemy              |
| Frontend            | React, TypeScript, Vite |
| Testing             | Pytest                  |
| Database migrations | Alembic                 |
| Version control     | Git, GitHub             |

## Architecture Overview

```text
                 User
                  |
                  v
          React Frontend
                  |
                  v
             FastAPI
                  |
                  v
          LangGraph Agent
                  |
          Request Classification
                  |
           Conditional Routing
             /          \
            /            \
           v              v
       RAG Pipeline    MCP Client
           |              |
           v              v
    Knowledge Base    MCP Server
           |              |
           v              v
    PostgreSQL +       Ticket Tools
       pgvector        (Read-only)
           |
           v
    Evidence Retrieval
           |
           v
    Grounded LLM Answer
           |
           v
     Answer / Escalation

    PostgreSQL Checkpointer
       Persistent State
```

## Project Structure

```text
enterprise-ai-support-agent/
│
├── backend/
│   ├── app/
│   │   ├── agents/
│   │   ├── api/
│   │   ├── core/
│   │   ├── db/
│   │   ├── llm/
│   │   ├── mcp/
│   │   ├── models/
│   │   ├── rag/
│   │   ├── repositories/
│   │   ├── schemas/
│   │   └── services/
│   │
│   ├── evaluation/
│   ├── sample_knowledge/
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
├── ml/
├── docs/
├── .env.example
├── .gitignore
└── README.md
```

## Local Development

### Prerequisites

- Python 3.12
- Node.js and npm
- PostgreSQL 16
- pgvector extension
- Gemini API key for Gemini provider usage
- Ollama, if using the local fallback provider

### 1. Clone the repository

```bash
git clone https://github.com/Naveengowtham2003/enterprise-ai-support-agent.git

cd enterprise-ai-support-agent
```

### 2. Configure environment variables

Create your local environment file from the example:

```powershell
Copy-Item .env.example .env
```

Update the local `.env` file with your own database credentials and API configuration.

Never commit `.env` or publish API keys and passwords.

### 3. Set up the backend

```powershell
python -m venv backend/.venv

.\backend\.venv\Scripts\Activate.ps1

pip install -r backend/requirements.txt
```

Configure PostgreSQL and the required pgvector extension before running the application.

````markdown
### 4. Start the backend

From the project root, activate the virtual environment and start FastAPI:

```powershell
python -m backend.run
```
````
