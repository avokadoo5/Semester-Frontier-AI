"""Оценка сохранённой LoRA-модели и построение confusion matrix."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from peft import PeftConfig, PeftModel
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from data import load_data, split_data, tokenize_data
from train import metrics

ROOT = Path(__file__).resolve().parents[1]


def main():
    model_dir = ROOT / "models" / "lora"
    if not (model_dir / "adapter_config.json").is_file():
        raise FileNotFoundError("Модель не найдена. Сначала выполните python src/train.py")

    _, _, test = split_data(load_data())
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    config = PeftConfig.from_pretrained(model_dir)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        config.base_model_name_or_path, num_labels=2, use_safetensors=True
    )
    model = PeftModel.from_pretrained(base_model, model_dir)
    tokenized = tokenize_data(test, tokenizer)
    use_gpu = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "eval"),
        per_device_eval_batch_size=16 if use_gpu else 8,
        dataloader_pin_memory=use_gpu,
        report_to="none",
        label_names=["labels"],
    )
    trainer = Trainer(model=model, args=args, processing_class=tokenizer)
    prediction = trainer.predict(tokenized)
    y_pred = np.argmax(prediction.predictions, axis=-1)
    values = metrics(test.label, y_pred)
    metrics_path = ROOT / "results" / "metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    existing["lora"] = values
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    matrix = confusion_matrix(test.label, y_pred)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "figures" / "confusion_matrix.png", dpi=160)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()

