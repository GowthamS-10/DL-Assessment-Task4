"""Task 4: DistilBERT pipelines, fine-tuning, and a TF-IDF comparison.

Run with Python 3.10–3.12 after installing requirements.txt. The script uses
a reproducible, stratified subset of IMDb so it can run on a modest machine.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
)

SEED = 42
MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = Path("artifacts/distilbert-imdb")
RESULTS = Path("comparison.json")
TRAIN_LIMIT = int(os.getenv("TRAIN_LIMIT", "2000"))
TEST_LIMIT = int(os.getenv("TEST_LIMIT", "500"))


def show_pipeline_examples() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    examples = ["The service was quick and friendly.", "I would not recommend this film."]
    encoded = tokenizer(examples, padding=True, truncation=True)
    print("\nTOKENIZER EXAMPLES")
    for sentence, ids, mask in zip(examples, encoded["input_ids"], encoded["attention_mask"]):
        print(json.dumps({"sentence": sentence, "tokens": tokenizer.convert_ids_to_tokens(ids),
                          "input_ids": ids, "attention_mask": mask}, indent=2))

    sentiment_text = [
        "A warm, funny film with a lovely cast.",
        "The plot drags and the ending makes no sense.",
        "It has a few good moments, but I would not watch it again.",
    ]
    ner_text = [
        "Satya Nadella met the team in Hyderabad.",
        "Microsoft opened an office in London last year.",
        "Ada Lovelace worked with Charles Babbage in England.",
    ]
    # Use the public SST-2 checkpoint for the inference demo; fine-tuning below starts from the base encoder.
    sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    print("\nSENTIMENT PIPELINE (3 sentences)")
    for text, result in zip(sentiment_text, sentiment(sentiment_text)):
        print(json.dumps({"text": text, **result}))
    print("\nNER PIPELINE (3 sentences)")
    for text, result in zip(ner_text, ner(ner_text)):
        json_safe_entities = [{**entity, "score": float(entity["score"])} for entity in result]
        print(json.dumps({"text": text, "entities": json_safe_entities}, ensure_ascii=False))


def load_subset():
    # IMDb is a balanced binary sentiment dataset; select after a seeded shuffle.
    ds = load_dataset("stanfordnlp/imdb")
    train = ds["train"].shuffle(seed=SEED).select(range(TRAIN_LIMIT))
    test = ds["test"].shuffle(seed=SEED).select(range(TEST_LIMIT))
    return train, test


def main() -> None:
    show_pipeline_examples()
    train, test = load_subset()
    train_text, y_train = list(train["text"]), np.asarray(train["label"])
    test_text, y_test = list(test["text"]), np.asarray(test["label"])

    # Keep measurements scoped to fitting and prediction; dataset download is excluded.
    baseline = make_pipeline(TfidfVectorizer(max_features=30_000, ngram_range=(1, 2),
                                             min_df=2, stop_words="english"),
                             LogisticRegression(max_iter=1000, random_state=SEED))
    start = time.perf_counter()
    baseline.fit(train_text, y_train)
    tfidf_train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    baseline_pred = baseline.predict(test_text)
    tfidf_inference_ms = (time.perf_counter() - start) * 1000 / len(test_text)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_tok = train.map(tokenize, batched=True, remove_columns=["text"])
    test_tok = test.map(tokenize, batched=True, remove_columns=["text"])
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2,
                    id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1})
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def metrics(eval_pred):
        logits, labels = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, pred),
                "f1": f1_score(labels, pred, average="macro")}

    args = TrainingArguments(
        output_dir="artifacts/checkpoints", num_train_epochs=2,
        per_device_train_batch_size=8, per_device_eval_batch_size=16,
        learning_rate=2e-5, weight_decay=0.01, seed=SEED,
        eval_strategy="epoch", save_strategy="no", report_to="none",
        fp16=bool(__import__("torch").cuda.is_available()),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_tok,
                      eval_dataset=test_tok, data_collator=collator,
                      processing_class=tokenizer, compute_metrics=metrics)
    start = time.perf_counter()
    trainer.train()
    transformer_train_seconds = time.perf_counter() - start
    evaluation = trainer.evaluate()
    # Benchmark the same unbatched request shape used by the FastAPI endpoint.
    predictor = pipeline("text-classification", model=trainer.model, tokenizer=tokenizer,
                         device=0 if __import__("torch").cuda.is_available() else -1)
    sample = test_text[:min(100, len(test_text))]
    start = time.perf_counter()
    for text in sample:
        predictor(text, truncation=True, max_length=256)
    transformer_inference_ms = (time.perf_counter() - start) * 1000 / len(sample)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    rows = [
        {"model": "TF-IDF + Logistic Regression", "accuracy": accuracy_score(y_test, baseline_pred),
         "macro_f1": f1_score(y_test, baseline_pred, average="macro"),
         "training_seconds": round(tfidf_train_seconds, 2),
         "inference_ms_per_text": round(tfidf_inference_ms, 2)},
        {"model": "DistilBERT (Trainer, 2 epochs)", "accuracy": evaluation["eval_accuracy"],
         "macro_f1": evaluation["eval_f1"],
         "training_seconds": round(transformer_train_seconds, 2),
         "inference_ms_per_text": round(transformer_inference_ms, 2)},
    ]
    RESULTS.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("\nCOMPARISON (same IMDb subset; inference is per text)")
    print(f"{'Model':38} {'Accuracy':>9} {'Macro F1':>9} {'Train s':>9} {'Infer ms':>9}")
    for row in rows:
        print(f"{row['model']:38} {row['accuracy']:9.4f} {row['macro_f1']:9.4f} "
              f"{row['training_seconds']:9.2f} {row['inference_ms_per_text']:9.2f}")
    print(f"\nSaved model: {MODEL_DIR}; metrics: {RESULTS}")


if __name__ == "__main__":
    main()
