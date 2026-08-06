# FoundLost Vision AI Microservice

Dedicated FastAPI service for generating OpenAI CLIP visual embeddings and performing fast vector similarity ranking for Lost & Found items.

## API Endpoints

- `GET /health`: Health check and model load status.
- `POST /embed`: Upload image file -> returns L2-normalized 512-dim CLIP embedding vector.
- `POST /rank-candidates`: Receive target embeddings & candidate vectors -> returns fast cosine similarity scores.

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Runs on `http://localhost:8000`.

## Testing

```bash
pytest test_main.py
```
