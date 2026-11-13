## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # renseigner GROQ_API_KEY
# placer les PDF dans data/raw/<cours>/<chapitre>.pdf
python -m scripts.ingest                              # chunking + embeddings + index Chroma
uvicorn app.main:app                                  # API sur http://127.0.0.1:8000/docs
```

## API

| Route | Description |
|---|---|
| `GET /documents` | Chapitres indexés |
| `POST /quiz/generate` | `{"prompt": "...", "doc_id": null, "n_questions": 10}` → QCM en JSON |

Le champ `status` vaut `ok`, `partial`, `no_answer` (hors périmètre), `insufficient_content` ou `error`.