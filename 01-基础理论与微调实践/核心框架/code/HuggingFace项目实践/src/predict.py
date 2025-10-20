"""
模型推理模块

该模块提供了一个函数，用于加载微调后的情感分析模型并对输入文本进行预测。
"""
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from . import config

# 在模块加载时初始化模型和分词器，以避免重复加载
print(f"--- 正在加载模型和分词器: {config.TRAINING_OUTPUT_DIR} ---")
try:
    # 加载本地训练好的模型以及分词器
    # tokenizer = AutoTokenizer.from_pretrained(config.TRAINING_OUTPUT_DIR)
    # model = AutoModelForSequenceClassification.from_pretrained(config.TRAINING_OUTPUT_DIR)

    # 加载我上传到Hugging Face的模型
    tokenizer = AutoTokenizer.from_pretrained(config.HUB_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(config.HUB_MODEL_ID)
    print("--- 模型和分词器加载完成 ---")
except OSError:
    print(f"错误：无法在 '{config.TRAINING_OUTPUT_DIR}' 找到模型或分词器。")
    print("请确保模型已经训练并保存在正确的目录中。")
    # 在无法加载模型时，将它们设置成None
    tokenizer = None
    model = None

def predict_sentiment(text: str):
    """
    使用微调后的模型对输入文本进行情感分析。

    Args:
        text (str): 待分析的文本。

    Returns:
        dict: 包含预测标签和分数的字典, 如果模型未加载则返回错误信息。
    """
    if not tokenizer or not model:
        return {"error": "模型或分词器未能成功加载，无法进行预测。"}

    print(f"--- 正在对文本进行情感分析: '{text}' ---")
    
    # 使用分词器对文本进行编码
    inputs = tokenizer(
        text, 
        return_tensors="pt", 
        truncation=True, 
        max_length=config.MAX_LENGTH
    )

    # 模型推理
    with torch.no_grad():
        logits = model(**inputs).logits

    # 获取预测的类别ID
    predicted_class_id = logits.argmax().item()
    
    # 将ID转换为标签
    # ChnSentiCorp 数据集标签: 0 -> 负面, 1 -> 正面
    label_map = {0: "负面", 1: "正面"}
    predicted_label = label_map.get(predicted_class_id, "未知")
    
    # 计算概率分数
    probabilities = torch.softmax(logits, dim=1).squeeze()
    predicted_score = probabilities[predicted_class_id].item()

    result = {"label": predicted_label, "score": predicted_score}
    print(f"--- 分析结果: {result} ---")
    return result

if __name__ == '__main__':
    # 示例用法
    if tokenizer and model:
        test_text_pos = "这家餐厅的菜品味道很棒，服务也很好！"
        predict_sentiment(test_text_pos)

        test_text_neg = "电影情节拖沓，演员表现也很一般。"
        predict_sentiment(test_text_neg)
    else:
        print("由于模型未能加载，无法执行示例预测。")