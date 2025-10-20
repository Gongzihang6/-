"""
主执行脚本

该脚本是项目的入口点，负责按顺序执行整个模型训练流程，包括：
1. 数据加载和预处理
2. 分词器和模型加载
3. 模型训练、评估和上传
"""
from src import config
from src.data import load_and_prepare_data
from src.models import load_tokenizer, load_model
from src.training import train_model

def main():
    """
    主函数，执行完整的训练流程。
    """
    # 1. 加载并准备数据
    tokenizer = load_tokenizer(config.MODEL_CHECKPOINT)
    tokenized_datasets = load_and_prepare_data(tokenizer)

    # 2. 加载模型
    model = load_model(config.MODEL_CHECKPOINT, num_labels=config.NUM_LABELS)

    # 3. 训练模型
    train_model(
        model=model,
        tokenizer=tokenizer,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
    )

if __name__ == "__main__":
    # 在Hugging Face Hub上进行身份验证
    # from huggingface_hub import notebook_login
    # notebook_login()
    main()