# Transformers: pipelines, fine-tuning and serving

This project fine-tunes `distilbert-base-uncased` for binary IMDb review sentiment and compares it with a TF-IDF + logistic regression baseline. The training script also prints tokenizer output for two sentences, then runs sentiment and named-entity pipelines on three sentences apiece.

## Run it

Use Python 3.10–3.12. Install the packages in `requirements.txt`; install a CUDA-enabled PyTorch build separately if you want GPU training. The first run downloads IMDb and the pretrained checkpoints, so it needs an internet connection.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python SaveTask4.py
```

By default the script uses 2,000 training and 500 test reviews, seed 42, and two epochs. Adjust `TRAIN_LIMIT` and `TEST_LIMIT` environment variables to change the subset. It reports macro F1 and accuracy for both models, plus fit time and per-review inference time. Training and inference timings are measured on the current hardware and will vary; dataset download and tokenization are excluded from training time. Results are written to `comparison.json`; the saved model goes in `artifacts/distilbert-imdb/`.

## API

After training, launch the API:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```

Request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType 'application/json' -Body '{"text":"A thoughtful story with a strong cast."}'
```

The response has a label and softmax confidence, for example `{"label":"POSITIVE","confidence":0.97}`. The model and tokenizer are loaded once when the module starts. Missing/empty text and whitespace-only text return HTTP 422. FastAPI's interactive page is at `http://127.0.0.1:8000/docs`.

## BERT and GPT (five lines)

1. BERT uses a Transformer encoder, so each token can attend to context on both its left and right.
2. GPT uses a causal decoder, so each generated token attends only to earlier tokens.
3. BERT is commonly trained with masked-token objectives and works well for understanding and classification.
4. GPT is trained autoregressively and is a natural fit for text generation and continuation.
5. For this labeled sentiment task I would use DistilBERT: it is an encoder classifier, smaller than BERT-base, and fits the task without generating text.

## Screenshot and results

The comparison table is printed by `SaveTask4.py` and saved in `comparison.json` after a successful run. Capture the live `/docs` response or a `POST /predict` response after training for the submission screenshot; no model artifact or API response is bundled here before that run.
