"""Загрузка, очистка, разбиение и токенизация комментариев YouTube."""

from pathlib import Path
from typing import Tuple
import urllib.request
import zipfile

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[1]
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00380/YouTube-Spam-Collection-v1.zip"


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Приводит разные варианты схемы источника к колонкам text и label."""
    columns = {str(c).lower(): c for c in frame.columns}
    text_col = columns.get("text") or columns.get("content") or columns.get("comment")
    label_col = columns.get("label") or columns.get("class") or columns.get("spam")
    if text_col is None or label_col is None:
        raise ValueError(f"Не найдены текст и метка в колонках {list(frame.columns)}")
    result = frame[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    result["text"] = result["text"].fillna("").astype(str)
    result["label"] = result["label"].map(lambda value: int(str(value).lower() in {"1", "spam", "true"}))
    return result[["text", "label"]].drop_duplicates().reset_index(drop=True)


def _load_uci() -> pd.DataFrame:
    """Скачивает архив UCI и объединяет пять CSV-файлов коллекции."""
    cache = ROOT / "data" / "YouTube-Spam-Collection-v1.zip"
    if not cache.exists():
        urllib.request.urlretrieve(UCI_URL, cache)
    frames = []
    with zipfile.ZipFile(cache) as archive:
        for name in archive.namelist():
            if name.lower().startswith("youtube") and name.lower().endswith(".csv"):
                with archive.open(name) as stream:
                    frames.append(pd.read_csv(stream))
    if not frames:
        raise RuntimeError("В архиве UCI не найдены CSV-файлы")
    return _normalise(pd.concat(frames, ignore_index=True))


def load_data() -> pd.DataFrame:
    """Загружает YouTube Spam Collection через HF, с fallback на UCI.

    Возвращает DataFrame с колонками ``text`` и ``label``, где 1 означает spam.
    """
    try:
        from datasets import load_dataset

        loaded = load_dataset("qgyd2021/spam_detect", data_files="youtube_spam_collection.jsonl")
        split = loaded["train"] if hasattr(loaded, "keys") and "train" in loaded else loaded
        frame = split.to_pandas() if hasattr(split, "to_pandas") else pd.DataFrame(split)
        return _normalise(frame)
    except Exception as error:
        print(f"HF недоступен ({error}), используется архив UCI")
        return _load_uci()


def split_data(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Делит данные на train/validation/test в пропорции 80/10/10."""
    clean = df[["text", "label"]].copy()
    clean["text"] = clean["text"].fillna("").astype(str)
    train, temp = train_test_split(clean, test_size=0.2, random_state=seed, stratify=clean["label"])
    validation, test = train_test_split(temp, test_size=0.5, random_state=seed, stratify=temp["label"])
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def tokenize_data(dataset, tokenizer):
    """Токенизирует DataFrame, Dataset или DatasetDict с обработкой пропусков."""
    if isinstance(dataset, pd.DataFrame):
        texts = dataset["text"].fillna("").astype(str).tolist()
        features = tokenizer(
            texts, padding="max_length", truncation=True, max_length=128,
            return_token_type_ids=False, return_tensors="pt",
        )
        features["labels"] = torch.tensor(dataset["label"].tolist(), dtype=torch.long)
        return TokenizedComments(features)

    def tokenize(batch):
        texts = ["" if value is None else str(value) for value in batch["text"]]
        return tokenizer(texts, padding="max_length", truncation=True, max_length=128)

    return dataset.map(tokenize, batched=True)


class TokenizedComments(Dataset):
    """Предоставляет Trainer доступ к токенам и меткам отдельных комментариев."""

    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features["labels"])

    def __getitem__(self, index):
        return {name: values[index] for name, values in self.features.items()}

