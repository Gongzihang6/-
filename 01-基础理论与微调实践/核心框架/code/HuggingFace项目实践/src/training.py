"""
模型训练模块

该模块负责配置和执行模型的训练、评估和上传流程。
"""
import numpy as np
import evaluate     # 加载评估指标的库，用于计算模型在评估数据集上的性能
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from . import config

# 加载评估指标
accuracy_metric = evaluate.load(config.METRIC_NAME)     # 返回一个计算config.METRIC_NAME指标的函数

def compute_metrics(eval_pred: tuple) -> dict:
    """
    计算并返回评估指标。

    Args:
        eval_pred (tuple): 包含模型预测和真实标签的具名元组，
                           其中 predictions 是模型输出的原始预测值，
                           labels 是真实标签。

    Returns:
        dict: 包含计算出的准确率的字典。
    """
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy_metric.compute(predictions=predictions, references=labels)

def train_model(model, tokenizer, train_dataset, eval_dataset):
    """
    配置并执行模型的训练、评估和上传。

    Args:
        model: 待训练的模型。
        tokenizer: 分词器实例。
        train_dataset (Dataset): 训练数据集。
        eval_dataset (Dataset): 评估数据集。
    """
    print("--- 开始配置训练参数 ---")
    # 定义训练参数
    training_args = TrainingArguments(
        output_dir=config.TRAINING_OUTPUT_DIR,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=config.PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        eval_strategy=config.EVALUATION_STRATEGY,
        save_strategy=config.SAVE_STRATEGY,
        load_best_model_at_end=config.LOAD_BEST_MODEL_AT_END,
        logging_steps=config.LOGGING_STEPS,
        push_to_hub=config.PUSH_TO_HUB,
        hub_model_id=config.HUB_MODEL_ID,
    )

    # 定义数据整理器
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 初始化Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("--- 开始模型训练 ---")
    trainer.train()
    print("--- 模型训练完成 ---")


    # `trainer.model` 此刻就是内存中加载的最佳模型
    # 我们直接调用模型自身的 save_pretrained 方法，这会强制执行文件写入
    trainer.model.save_pretrained(config.TRAINING_OUTPUT_DIR)
    # 分词器也需要用同样的方式保存
    tokenizer.save_pretrained(config.TRAINING_OUTPUT_DIR)
    print(f"--- 最终模型已保存到: {config.TRAINING_OUTPUT_DIR} ---")


    if config.PUSH_TO_HUB:
        print("--- 开始将模型上传到Hugging Face Hub ---")
        trainer.push_to_hub()
        print(f"--- 模型已成功上传到: https://huggingface.co/{config.HUB_MODEL_ID} ---")