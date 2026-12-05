# EpiShield AI 🦠

**EpiShield AI** is an AI-powered epidemic risk prediction and resource allocation system. It analyzes disease data, forecasts future cases, identifies high-risk regions, and assigns priority scores to help decision-makers distribute limited medical resources efficiently. The system also compares different allocation scenarios to support data-driven decisions and improve epidemic preparedness.

## Run the data pipeline interface

Start the FastAPI backend from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn Src.Backend.app:app --reload
```

Open `http://127.0.0.1:8000/ui/` for the project overview and `http://127.0.0.1:8000/ui/data-pipeline.html` for the data pipeline page. The pipeline page shows the latest run status, total rows read and loaded, row counts by source file and database table, the last execution time, and any failure message. While a run is active, the page checks `/pipeline/status` every two seconds. The backend API documentation is at `http://127.0.0.1:8000/docs`.

## Phase 2 dashboard

Open `http://127.0.0.1:8000/ui/dashboard.html` for the dashboard workspace. It includes an overview, regional forecasting, risk assessment with regional reference points, simulated resource allocation, and the Azure-backed RAG assistant. The dashboard reads `/forecast`, `/risk`, `/allocation`, `/allocation/summary`, `/trends`, `/regions`, and `/assistant` from the same FastAPI backend. Trend history and regional locations are read from the processed project CSVs. The map uses region centroid dots and does not show administrative boundaries. Forecast, risk, and allocation values are generated project artifacts; their dates are shown in the UI, and allocation quantities are explicitly marked as simulated.

The interface can also be hosted separately. Add `?api=http://127.0.0.1:8000` to its URL and set `FRONTEND_ORIGINS` in the backend environment to the frontend's origin so the browser's cross-origin request is allowed.

The current backend permits one successful pipeline run per database. Use a fresh empty test database before running the pipeline again.

## RAG assistant backend

The assistant uses Azure for embeddings, retrieval, and answer generation. Azure settings have been added to the local `.env` file and the `.env.example` template; `.env` is ignored by Git. Set `AZURE_OPENAI_API_KEY` to the Foundry resource key and `AZURE_SEARCH_API_KEY` to an Azure AI Search admin key. Keep both keys in `.env` and never commit them. The configured Foundry resource endpoint is `https://epishield-resource.services.ai.azure.com/openai/v1`; the configured Search endpoint is `https://epishield-rag-faris-2026.search.windows.net`.

The model deployments use Global Standard pay-as-you-go. Azure AI Search is on the Free tier. Model inference and embedding usage are billed by tokens; the Search service has no monthly charge on this tier. Indexing the corpus uses embedding tokens. The configured deployments are `gpt-4.1-mini` for answers and `text-embedding-3-small` for embeddings.

Start the FastAPI backend as described above, then build the cloud index once after adding the keys:

    Invoke-RestMethod -Method Post http://127.0.0.1:8000/assistant/index

Check the index with `GET http://127.0.0.1:8000/assistant/status`. Repeat the index request when curated source files change.

The UI can check GET /assistant/status, build or refresh the index with POST /assistant/index, and submit questions to POST /assistant using this JSON body:

    {
      "question": "Why is resource allocation described as a simulation?",
      "history": []
    }

The assistant returns an English answer and a sources array containing repository paths, titles, and any source data date. The initial corpus is configured in Src/RAG/knowledge_base/sources.json; dated forecast, risk, and allocation output rows are indexed into Azure AI Search for exact regional retrieval.

The RAG evaluation matrix is generated with RAGAS from `Src/RAG/evaluation/evaluation_dataset.json`. See `Src/RAG/evaluation/README.md` for setup and commands; evaluation generates answers and calls Azure evaluator deployments, so it incurs token usage.

## Model result APIs

The existing FastAPI backend exposes generated model outputs for the frontend:

- `GET /forecast` returns next-day forecasts. Add `?region=Toscana` to filter by region.
- `GET /risk` returns each regional risk score together with its indicator contributions and latest regional status. It accepts the same optional region filter.
- `GET /allocation` returns the simulated resource allocation and accepts the same optional region filter.

Each response includes `data_as_of`, `count`, and `data`. These endpoints serve the generated CSV artifacts under `Src/Forecasting/outputs`, `Src/Risk_Audit/outputs`, and `Src/Resource_Allocation/outputs`; regenerate those outputs with the project model workflows to refresh them. The current committed artifacts are dated January 2025, and allocation quantities are simulations. The existing `/pipeline/run` endpoint handles the Phase 1 data-loading pipeline; it does not automatically retrain or rerun the forecast, risk, or allocation workflows.
