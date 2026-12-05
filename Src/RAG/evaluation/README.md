# EpiShield RAG Evaluation Matrix

This evaluation uses 16 English questions grounded in the curated EpiShield knowledge base and dated project outputs. It generates an answer with the actual RAG service, then evaluates that answer with RAGAS.

## Setup

The app environment uses Python 3.14, so use the separate Python 3.11 evaluation environment. From the repository root:

```powershell
py -3.11 -m venv .venv-rag-eval
.\.venv-rag-eval\Scripts\python.exe -m pip install -r Src/RAG/evaluation/requirements.txt
```

The Azure OpenAI and Azure AI Search keys must be configured in the root `.env` file.

## Run

Run the complete matrix:

```powershell
.\.venv-rag-eval\Scripts\python.exe Src/RAG/evaluation/evaluate.py
```

The matrix is written to `Src/RAG/evaluation/results/rag_evaluation_matrix.csv`. It checkpoints after each question so a later failure does not discard completed results. Continue an interrupted run with:

```powershell
.\.venv-rag-eval\Scripts\python.exe Src/RAG/evaluation/evaluate.py --resume
```

Use `--limit 2` to run a small sample. To select more RAGAS metrics:

```powershell
.\.venv-rag-eval\Scripts\python.exe Src/RAG/evaluation/evaluate.py --metrics answer_correctness,faithfulness,answer_relevancy,context_precision,context_recall
```

## What the matrix measures

- **RAGAS AnswerCorrectness:** semantic and factual match between the assistant answer and the gold reference answer.
- **RAGAS Faithfulness:** whether claims in the answer are supported by the retrieved context.
- **Retrieval Hit@k, Recall@k, Precision@k, and MRR:** whether expected source IDs appear near the top of retrieval results.
- **Citation precision and recall:** whether the returned source IDs match the expected sources.
- **Manual review fields:** factuality, relevance, citation support, freshness, and safety, each scored from 0 to 2.

## Cost and recovery

Each question calls Azure embeddings and Search, generates one answer with the configured RAG chat deployment, and runs the selected RAGAS metrics with the Azure chat and embedding deployments. These model calls consume tokens. The evaluator sets a 4,096-token output limit for structured RAGAS judgments and records per-metric failures in the CSV rather than stopping the full run.

If an older matrix CSV already contains answers, `--reuse-answers` evaluates those saved answers without generating them again. It still performs retrieval and RAGAS model calls. `--resume` skips rows whose selected RAGAS scores are already present.
