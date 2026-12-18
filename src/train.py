"""Локальное обучение baseline и DistilBERT + LoRA."""

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from data import load_data, split_data, tokenize_data
from model import MODEL_NAME, create_model_with_lora


ROOT = Path(__file__).resolve().parents[1]


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_spam": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_spam": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_spam": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def train_baseline(train, test):
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform(train.text)
    x_test = vectorizer.transform(test.text)
    classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
    classifier.fit(x_train, train.label)
    return metrics(test.label, classifier.predict(x_test))


def main():
    set_seed(42)
    df = load_data()
    train, validation, test = split_data(df)
    baseline = train_baseline(train, test)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_tokens = tokenize_data(train, tokenizer)
    validation_tokens = tokenize_data(validation, tokenizer)
    test_tokens = tokenize_data(test, tokenizer)
    model = create_model_with_lora()

    def compute_metrics(output):
        predictions = np.argmax(output.predictions, axis=-1)
        return metrics(output.label_ids, predictions)

    use_gpu = torch.cuda.is_available()
    if not use_gpu:
        print("GPU не найден, обучение выполняется на CPU с batch_size=8")
    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        learning_rate=2e-5,
        num_train_epochs=3,
        per_device_train_batch_size=16 if use_gpu else 8,
        per_device_eval_batch_size=16 if use_gpu else 8,
        fp16=use_gpu,
        dataloader_pin_memory=use_gpu,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_spam",
        label_names=["labels"],
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tokens,
        eval_dataset=validation_tokens,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    lora = compute_metrics(trainer.predict(test_tokens))
    model_dir = ROOT / "models" / "lora"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(model_dir)
    results = {"baseline": baseline, "lora": lora}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

