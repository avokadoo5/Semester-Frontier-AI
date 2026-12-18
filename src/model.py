"""Создание классификатора DistilBERT с LoRA."""

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification


MODEL_NAME = "distilbert/distilbert-base-uncased"


def create_model_with_lora(
    model_name: str = MODEL_NAME,
    num_labels: int = 2,
    r: int = 16,
    lora_alpha: int = 32,
    target_modules=None,
):
    """Создаёт модель и печатает число обучаемых параметров."""
    if target_modules is None:
        target_modules = ["q_lin", "v_lin"] if "distilbert" in model_name.lower() else ["query", "value"]
    base = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, use_safetensors=True
    )
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    return model

