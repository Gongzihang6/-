from __future__ import annotations

from typing import Tuple

import numpy as np
from datasets import DatasetDict
from transformers import (
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)

# 定义一个函数，用于对每个样本中的文本字段进行分词处理
def preprocess_function(tokenizer):
    def _fn(examples):
        return tokenizer(examples["text"], truncation=True)

    return _fn

# 对整个数据集（包含训练集、测试集等）的所有文本数据应用分词预处理，并调整列名以兼容 Trainer
def tokenize_dataset(ag_news: DatasetDict, tokenizer) -> DatasetDict:
    tokenized = ag_news.map(preprocess_function(tokenizer), batched=True)   # 对每个样本中的文本字段进行分词处理
    # 统一标签列名为 labels，避免 Trainer 的兼容问题
    tokenized = tokenized.rename_column("label", "labels")
    return tokenized    # 返回经过分词和列名修改后的新数据集

# 定义模型在评估阶段如何计算性能指标。这个函数会在每次评估时被 Trainer 自动调用
def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]):
    """
    计算模型在评估集上的准确率。
    Args:
        eval_pred (Tuple[np.ndarray, np.ndarray]): 包含模型预测和真实标签的元组。
    Returns:
        dict: 包含准确率的字典，键为 "accuracy"，值为计算得到的准确率。
    """
    # 一个元组，包含模型的预测输出（可能是一个矩阵，每个样本在每个类别上的预测概率）和真实标签
    predictions, labels = eval_pred     
    preds = np.argmax(predictions, axis=-1)
    from sklearn.metrics import accuracy_score

    return {"accuracy": accuracy_score(labels, preds)}     # 返回准确率指标

# 这是一个辅助函数，用于创建和配置 TrainingArguments 对象。这个对象像一个“中央控制器”，集中管理了所有与训练过程相关的超参数。
def build_training_args(
    output_dir: str,
    logging_dir: str,
    num_train_epochs: int = 1,
    per_device_train_batch_size: int = 8,
    per_device_eval_batch_size: int = 8,
    max_steps: int = 500,
) -> TrainingArguments:
    return TrainingArguments(       # 创建并返回一个Trainer的核心参数配置对象TrainingArguments
        output_dir=output_dir,      # 一个字符串路径，指定训练过程中产生的所有文件（如模型检查点、训练日志等）的保存目录
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        max_steps=max_steps,        # 最大训练步数，超过这个值训练将停止。如果设置为 -1，则训练将持续到 num_train_epochs 完成
        logging_dir=logging_dir,    # 一个字符串路径，指定 TensorBoard 日志文件的保存目录。如果不指定，默认会在 output_dir 下创建一个 logs 子目录
        logging_steps=100,          # 每隔多少个训练步（step）就记录一次日志（如 loss、learning rate 等）

        eval_strategy ="steps",          # 每隔一定步数进行一次评估
        eval_steps=100,                       # 每100步评估一次（与logging_steps保持一致是个好习惯）
        save_strategy="steps",                # 保存策略与评估策略保持一致
        save_steps=100,                       # 每100步保存一次检查点
        load_best_model_at_end=True,          # 训练结束后，自动加载性能最好的那个模型检查点
        metric_for_best_model="accuracy",     # 判断最佳模型的指标，这里使用我们定义的 accuracy
        greater_is_better=True,               # 对于 accuracy 来说，越高越好
    )

# 这是一个辅助函数，用于创建和配置 Trainer 对象。
# Trainer 是 Hugging Face Transformers 库中的一个核心组件，负责处理模型的训练、评估和推理等任务。
def build_trainer(model, tokenizer, tokenized_ag_news: DatasetDict, training_args: TrainingArguments) -> Trainer:
    # 动态填充，智能的将批次中的样本填充到批次中的样本最长长度，而不是模型最大长度，避免浪费计算资源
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

# 这是一个辅助函数，用于训练模型。
def train_model(trainer: Trainer) -> None:
    print("\n--- 开始模型微调 ---")
    trainer.train()
    print("--- 模型微调完成 ---")

# 这是一个辅助函数，用于获取 Trainer 训练过程中保存的最佳模型路径。
# 如果 Trainer 检测到了最佳模型检查点（如通过监控验证集指标），则返回该路径；否则返回默认输出目录。
def best_model_path_or_default(trainer: Trainer, default_output_dir: str) -> str:
    best = getattr(trainer.state, "best_model_checkpoint", None)
    if best:
        print(f"\n加载最佳模型，路径: {best}")
        return best
    else:
        print("\n未检测到最佳模型检查点，使用输出目录作为加载路径。")
        return default_output_dir