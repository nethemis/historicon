# HistoriCon Telemetry Guide

HistoriCon uses **OpenTelemetry** (OTel) with **Jaeger** for distributed tracing across all components.

## Architecture

```
OpenWebUI (Docker :3000)
  │   [HTTP calls to guardrails]
  ▼
Guardrails Server (:8002) ──[OTel spans]──► Jaeger (:4318 OTLP)
  │
  │  [indirectly via /check-topic and /check-grounding]
  ▼
NLI Classifier (mDeBERTa, in-process)

MCP Server (:8001) ──[OTel spans]──► Jaeger
  │
  ▼
Retrieval (ChromaDB + CrossEncoder, in-process) ──[OTel spans]──► Jaeger

Pipeline Scripts ──[OTel spans]──► Jaeger
```

## Quick Start

### 1. Start Jaeger

```bash
docker compose up -d jaeger
```

Jaeger UI will be available at **http://localhost:16686**

### 2. Start the servers

```bash
# Terminal 1: Guardrails server (sends traces to Jaeger on port 4318)
uv run python agents/guardrails_server.py

# Terminal 2: MCP server (sends traces to Jaeger on port 4318)
uv run python agents/mcp_server.py
```

### 3. Run a query

After making some queries through OpenWebUI or directly via the MCP server, open Jaeger UI and search for service name **`historicon-rag-agent`**.

### 4. View traces

- Go to **http://localhost:16686**
- Select service: `historicon-rag-agent`
- Click **Find Traces**
- Click on a trace to see the full span hierarchy

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OTEL_AUTO_CONFIGURE` | `true` | Set to `false` to disable OTel (used in tests) |
| `OTEL_SERVICE_NAME` | `historicon-rag-agent` | Service name shown in Jaeger |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4318` | OTLP HTTP endpoint |
| `ENVIRONMENT` | `development` | Controls whether console exporter is enabled |

## Instrumented Components

### MCP Server (`agents/mcp_server.py`)
- **`search_documents`** span: `query`, `max_results`, `total_results`
- **`get_transcript_section`** span: `episode_name`, `start_time`, `end_time`, `lines_returned`
- **`list_podcast_info_sections`** span: `count`
- **`get_podcast_info_section`** span: `section_key`, `match_type`

### Guardrails Server (`agents/guardrails_server.py`)
- **`check_topic`** span: `query_preview`, `on_topic`
- **`check_grounding`** span: `response_preview`, `num_chunks`, `grounded`, `unverified_count`
- **`preload_classifier`** span: `status`

### Guardrails (`agents/guardrails.py`)
- **`load_classifier`** span: `model`, `status`
- **`check_on_topic`** span: `query_preview`, `on_topic_score`, `off_topic_score`, `result`
- **`check_grounding`** span: `response_preview`, `entailment_score`, `chunks_checked`, `result`
- **`check_grounding_detailed`** span: `sentences_checked`, `unverified_count`, `result`

### Retrieval (`agents/retrieval.py`)
- **`ChromaRetriever_init`** span: `device`, `embedding_model`, `reranking_model`, `document_count`
- **`ChromaRetriever_search`** span: `query`, `max_results`, `chroma_results_count`, `reranked_count`
- **`search_transcripts`** span: `query`, `max_results`, `num_chunks`, `summary_length`

### Create Embeddings (`scripts/create_embeddings.py`)
- **`DocumentIndexer_init`** span: `device`, `embedding_model`, `collection_name`
- **`index_file`** span: `file_name`, `content_hash`, `stored_chunks`, `status`
- **`store_chunks`** span: `num_chunks`
- **`index_all_transcripts`** span: `total_files`, `files_to_index`, `successful`, `failed`

### OpenWebUI Filter (`openwebui/historicon_filter.py`)
- Console logs with `[HistoriCon inlet]` / `[HistoriCon outlet]` prefixes
- Logs guardrails trace IDs from response headers for Jaeger correlation

## Development Mode

In `development` environment (default), traces are printed to console **and** sent to Jaeger:

```
✅ OpenTelemetry configured: OTLP + console
   Service: historicon-rag-agent
   Environment: development
   OTLP Endpoint: http://localhost:4318
   Jaeger UI: http://localhost:16686
```

## Production Mode

Set `ENVIRONMENT=production` to disable the console exporter and only send to Jaeger:

```bash
ENVIRONMENT=production uv run python agents/mcp_server.py
```

## Tests

Tests disable OTel entirely via `OTEL_AUTO_CONFIGURE=false` (set in `tests/conftest.py`):

```bash
# OTel disabled automatically during tests
uv run pytest tests/ -v
```

## Disabling Jaeger Persistence

By default, Jaeger uses in-memory storage — traces are lost on container restart. This is fine for development. For production, you can configure BadgerDB or Cassandra storage via Jaeger environment variables.

## Troubleshooting

**Traces not appearing in Jaeger:**
1. Verify Jaeger is running: `docker compose ps jaeger`
2. Check OTLP endpoint is reachable: `curl http://localhost:4318`
3. Verify `OTEL_AUTO_CONFIGURE` is not set to `false`
4. Check for connection errors in server stdout

**Slow startup due to console exporter:**
Set `ENVIRONMENT=production` to disable console span output.
