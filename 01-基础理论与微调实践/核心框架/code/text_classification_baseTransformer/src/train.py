from __future__ import annotations

from typing import Tuple

import numpy as np
from datasets import DatasetDict
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)


def preprocess_function(tokenizer):
    def _fn(examples):
        return tokenizer(examples["text"], truncation=True)

    return _fn


def tokenize_dataset(ag_news: DatasetDict, tokenizer) -> DatasetDict:
    tokenized = ag_news.map(preprocess_function(tokenizer), batched=True)
    # 统一标签列名为 labels，避免 Trainer 的兼容问题
    tokenized = tokenized.rename_column("label", "labels")
    return tokenized


def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=-1)
    from sklearn.metrics import accuracy_score

    return {"accuracy": accuracy_score(labels, preds)}


def build_training_args(
    output_dir: str,
    logging_dir: str,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 8,
    per_device_eval_batch_size: int = 8,
    max_steps: int = 500,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        max_steps=max_steps,
        logging_dir=logging_dir,
        logging_steps=100,
    )


def build_trainer(model, tokenizer, tokenized_ag_news: DatasetDict, training_args: TrainingArguments) -> Trainer:
    data_collator = DataCollatorWithPadding(tokenizer)
    return Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ag_news["train"].shuffle(seed=42),
        eval_dataset=tokenized_ag_news["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )


def train_model(trainer: Trainer) -> None:
    print("\n--- 开始模型微调 ---")
    trainer.train()
    print("--- 模型微调完成 ---")


def best_model_path_or_default(trainer: Trainer, default_output_dir: str) -> str:
    best = getattr(trainer.state, "best_model_checkpoint", None)
    if best:
        print(f"\n加载最佳模型，路径: {best}")
        return best
    else:
        print("\n未检测到最佳模型检查点，使用输出目录作为加载路径。")
        return default_output_dir