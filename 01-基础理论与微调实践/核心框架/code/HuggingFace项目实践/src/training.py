from __future__ import annotations

from typing import Optional

from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

from .metrics import compute_metrics


def build_training_args(
    output_dir: str,
    logging_dir: str,
    learning_rate: float = 2e-5,
    per_device_train_batch_size: int = 16,
    per_device_eval_batch_size: int = 16,
    num_train_epochs: int = 1,
    weight_decay: float = 0.01,
):
    # 注意：为兼容当前 transformers 版本，不设置 evaluation/save 策略相关参数
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=weight_decay,
        logging_dir=logging_dir,
        logging_steps=100,
    )


def build_trainer(model, tokenizer, train_dataset, eval_dataset, training_args: TrainingArguments) -> Trainer:
    data_collator = DataCollatorWithPadding(tokenizer)
    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        data_collator=data_collator,
    )