"""
数据处理模块

该模块负责：
1. 从Hugging Face Hub加载数据集。
2. 对数据集进行探索和预处理，包括分词、填充和格式转换。
"""
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
from . import config


def load_and_prepare_data(tokenizer: AutoTokenizer) -> DatasetDict:
    """
    从Hugging Face Hub加载ChnSentiCorp数据集并进行预处理。

    步骤:
    1. 使用 `load_dataset` 从Hub加载 "lansinuote/ChnSentiCorp"。
    2. 加载指定的分词器。
    3. 定义一个预处理函数，用于对文本进行分词、截断和填充。
    4. 使用 `.map()` 方法将预处理函数并行应用于整个数据集。
    5. 移除原始的'text'列，并将'label'列重命名为'labels'以适应模型输入。
    6. 将数据集格式设置为PyTorch张量。

    Args:
        tokenizer (AutoTokenizer): 用于预处理的分词器，通常与模型检查点一致。

    Returns:
        DatasetDict: 经过预处理并准备好用于训练和评估的数据集。
    """
    # 1. 从Hub加载数据集
    print("--- 正在从Hugging Face Hub加载数据集... ---")
    dataset = load_dataset(config.DATASET_NAME)
    print("--- 数据集结构 ---")
    print(dataset)
    print("\n--- 训练集示例 ---")
    print(dataset['train'][:5])

    # 2. 编写预处理函数
    def preprocess_function(examples):
        return tokenizer(
            examples[config.TEXT_COLUMN],
            truncation=True,
            padding='max_length',
            max_length=config.MAX_LENGTH
        )

    # 4. 使用 .map() 应用预处理
    print("\n--- 正在预处理数据集... ---")
    # .map() 的第一个参数必须是一个 "可调用对象" (callable)，
    # 通俗地说，它期待的是一个函数名（或函数定义），而不是调用该函数后得到的 结果。
    tokenized_datasets = dataset.map(preprocess_function, batched=True)

    # 5. 移除和重命名列
    # 此时，原始的 text 列（原始字符串）已经不再需要了。
    # 模型只需要 input_ids, attention_mask 和 labels。移除它可以使数据集更整洁，并节省一点空间。
    tokenized_datasets = tokenized_datasets.remove_columns([config.TEXT_COLUMN])
    tokenized_datasets = tokenized_datasets.rename_column(config.LABEL_COLUMN, 'labels')

    # 6. 设置为PyTorch张量格式
    # 默认情况下，datasets 库（基于 Apache Arrow）在被索引时返回的是 Python 的基本类型（如 list, int）
    # 这使得数据集可以直接被 PyTorch 的 DataLoader 使用，DataLoader 在构建批次 (batch) 时会自动将这些张量堆叠 (stack) 起来，形成模型所需的批处理张量。
    tokenized_datasets.set_format('torch')

    print("--- 预处理完成 ---")
    return tokenized_datasets