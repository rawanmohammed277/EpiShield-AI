# EpiShield AI 🦠

**EpiShield AI** is an AI-powered epidemic risk prediction and resource allocation system. It analyzes disease data, forecasts future cases, identifies high-risk regions, and assigns priority scores to help decision-makers distribute limited medical resources efficiently. The system also compares different allocation scenarios to support data-driven decisions and improve epidemic preparedness.

## Run the data pipeline interface

Start the FastAPI backend from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn Src.Backend.app:app --reload
```

Open `http://127.0.0.1:8000/ui/` to use the interface. It shows the latest run status, total rows read and loaded, row counts by source file and database table, the last execution time, and any failure message. While a run is active, the page checks `/pipeline/status` every two seconds. The backend API documentation is at `http://127.0.0.1:8000/docs`.

## Phase 2 dashboard

Open `http://127.0.0.1:8000/ui/dashboard.html` for the dashboard workspace. It includes an overview, regional forecasting, risk assessment with regional reference points, simulated resource allocation, and the local RAG assistant. The dashboard reads `/forecast`, `/risk`, `/allocation`, `/allocation/summary`, `/trends`, `/regions`, and `/assistant` from the same FastAPI backend. Trend history and regional locations are read from the processed project CSVs. The map uses region centroid dots and does not show administrative boundaries. Forecast, risk, and allocation values are generated project artifacts; their dates are shown in the UI, and allocation quantities are explicitly marked as simulated.

The interface can also be hosted separately. Add `?api=http://127.0.0.1:8000` to its URL and set `FRONTEND_ORIGINS` in the backend environment to the frontend's origin so the browser's cross-origin request is allowed.

The current backend permits one successful pipeline run per database. Use a fresh empty test database before running the pipeline again.

## Local RAG assistant backend

The assistant backend uses Ollama locally; it does not require a cloud API key. Install Ollama, then download the chat and multilingual embedding models:

    ollama pull qwen3:8b
    ollama pull embeddinggemma-2:270m

Merge the local RAG settings from .env.example into the existing project .env if you need to customize them; preserve the database settings already there. Keep .env private. Start Ollama, then start the FastAPI backend as described above.

The UI can check GET /assistant/status, build or refresh the index with POST /assistant/index, and submit questions to POST /assistant using this JSON body:

    {
      "question": "Why is resource allocation described as a simulation?",
      "history": []
    }

The assistant returns an English answer and a sources array containing repository paths, titles, and any source data date. The initial corpus is configured in Src/RAG/knowledge_base/sources.json; structured forecast and risk output files are deliberately excluded from the text index because their dated values should be queried as data. The local vector index is stored under Src/RAG/storage/ and is excluded from Git.

## Model result APIs

The existing FastAPI backend exposes generated model outputs for the frontend:

- `GET /forecast` returns next-day forecasts. Add `?region=Toscana` to filter by region.
- `GET /risk` returns each regional risk score together with its indicator contributions and latest regional status. It accepts the same optional region filter.
- `GET /allocation` returns the simulated resource allocation and accepts the same optional region filter.

Each response includes `data_as_of`, `count`, and `data`. These endpoints serve the generated CSV artifacts under `Src/Forecasting/outputs`, `Src/Risk_Audit/outputs`, and `Src/Resource_Allocation/outputs`; regenerate those outputs with the project model workflows to refresh them. The current committed artifacts are dated January 2025, and allocation quantities are simulations. The existing `/pipeline/run` endpoint handles the Phase 1 data-loading pipeline; it does not automatically retrain or rerun the forecast, risk, or allocation workflows.
