# RAG Assistant Backend

The RAG service runs locally through Ollama and is exposed by the existing FastAPI application. It answers in English and returns repository citations with each answer. It does not change or serve the frontend.

## Local models

Default model settings are:

- Chat: qwen3:8b
- Embeddings: embeddinggemma-2:270m
- Ollama base URL: http://127.0.0.1:11434

These can be overridden in the project-root .env. No API key is used. Keep the SQLite vector store under Src/RAG/storage/; Git ignores this directory.

## API contract

### GET /assistant/status

Returns whether a vector index exists and the configured local models:

    {
      "status": "not_indexed",
      "provider": "ollama",
      "ollama_base_url": "http://127.0.0.1:11434",
      "chat_model": "qwen3:8b",
      "embedding_model": "embeddinggemma-2:270m",
      "indexed_sources": 0,
      "indexed_chunks": 0
    }

### POST /assistant/index

Reads sources marked with index=true in knowledge_base/sources.json, chunks and embeds them, then rebuilds the local SQLite index. It accepts no request body. Call this after adding or changing corpus documents.

### POST /assistant

Request:

    {
      "question": "Why is resource allocation described as a simulation?",
      "history": [
        {"role": "user", "content": "What does the project do?"},
        {"role": "assistant", "content": "It analyzes historical COVID-19 data."}
      ]
    }

History is optional and accepts at most the last eight user/assistant messages. The UI should send the current question separately in question.

Response:

    {
      "answer": "The resource pools are demonstration assumptions, not verified stock figures. [S1]",
      "sources": [
        {
          "id": "S1",
          "source_id": "resource-allocation-method",
          "title": "Resource Allocation Method and Limitations",
          "path": "Src/Resource_Allocation/README.md",
          "data_as_of": "2025-01-08",
          "score": 0.78
        }
      ],
      "model": "qwen3:8b"
    }

An empty index or unavailable Ollama produces HTTP 503 with a diagnostic detail. Invalid request fields produce HTTP 422.

## Source handling

Markdown, TXT, and CSV files listed in the manifest are supported. Curated project reports are embedded in the vector store. Dated regional outputs are not embedded as free text; when a user names a region, the service reads that region's exact rows and passes them with the source date. This keeps forecast, risk, and simulated allocation figures traceable to their dated CSV outputs.

The initial corpus includes project documentation and reports. Medical/public-health source links from external organizations are not fetched automatically; add reviewed files and their metadata to the manifest before indexing them.
