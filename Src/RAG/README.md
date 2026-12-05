# RAG Assistant Backend

The RAG service is exposed by the existing FastAPI application. It answers in English and returns repository citations with each answer. It does not change or serve the frontend. Embeddings, vector search, and answer generation all use Azure.

## Azure cloud RAG

The project `.env` already contains the non-secret Azure RAG settings. Fill in `AZURE_OPENAI_API_KEY` with the Foundry resource key and `AZURE_SEARCH_API_KEY` with the Search admin key. The same values appear in `.env.example`; keep `.env` private because it is ignored by Git. The Azure mode uses:

- Azure OpenAI v1 at `https://epishield-resource.services.ai.azure.com/openai/v1` for `text-embedding-3-small` embeddings and `gpt-4.1-mini` answers.
- Azure AI Search for vector and hybrid retrieval, including the generated regional CSV rows.
- The Azure AI Search Free tier for development. Free-tier capacity is limited and can be reclaimed after inactivity. A paid Search tier has an hourly service charge, so do not upgrade if the requirement is zero idle cost.
- Standard/pay-as-you-go model deployments. These are billed for inference tokens; avoid Provisioned/PTU deployments, which reserve paid capacity.

Azure resources are created. Start the backend and call `POST /assistant/index` once to upload the curated repository corpus and dated regional rows to Azure AI Search. Repeat indexing when those local project sources change. `GET /assistant/status` reports whether the cloud index contains documents.

## API contract

### GET /assistant/status

Returns whether the Azure vector index exists and the configured deployments.

    {
      "status": "not_indexed",
      "provider": "azure",
      "chat_model": "gpt-4.1-mini",
      "embedding_model": "text-embedding-3-small",
      "search_index": "epishield-rag",
      "indexed_sources": 0,
      "indexed_chunks": 0
    }

### POST /assistant/index

Reads sources marked with index=true in knowledge_base/sources.json, chunks and embeds them, then rebuilds the configured Azure AI Search index. Dated generated regional rows are also uploaded for exact regional retrieval. It accepts no request body. Call this after adding or changing corpus documents.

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
      "model": "gpt-4.1-mini"
    }

An empty index or unavailable Azure service produces HTTP 503 with a diagnostic detail. Invalid request fields produce HTTP 422.

## Source handling

Markdown, TXT, and CSV files listed in the manifest are supported. Curated project reports are embedded in the vector store. Dated regional outputs are not embedded as free text; when a user names a region, the service reads that region's exact rows and passes them with the source date. This keeps forecast, risk, and simulated allocation figures traceable to their dated CSV outputs.

The initial corpus includes project documentation, reports, and dated generated regional rows uploaded to Azure AI Search. Region-specific retrieval requests exact matching rows from that cloud index. Medical/public-health source links from external organizations are not fetched automatically; add reviewed files and their metadata to the manifest before indexing them.

## RAGAS evaluation matrix

The evaluation set and runner are in `Src/RAG/evaluation/`. The matrix generates answers through the RAG service, then scores each answer with RAGAS `AnswerCorrectness` and `Faithfulness` by default. It also records retrieval metrics, expected sources, citations, and reviewer fields. See `Src/RAG/evaluation/README.md` for setup and execution. Evaluation uses Azure model and embedding tokens; the CSV is checkpointed after every case.

## Evaluation matrix

The code-based gold set, runner, metrics, and human scoring rubric are in `Src/RAG/evaluation/`. See its README for retrieval-only and optional answer-generation commands. Answer generation is opt-in because it uses Azure chat tokens.
