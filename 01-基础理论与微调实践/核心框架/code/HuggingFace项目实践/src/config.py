"""
配置模块

该文件用于存放项目范围内的常量和配置，以便于集中管理和修改。
遵循将配置与代码分离的最佳实践。
"""


# Hugging Face Hub 相关配置
# 数据集配置
DATASET_NAME = "lansinuote/ChnSentiCorp"
NUM_LABELS = 2

# 模型配置
# 实践项目.md中提到了 hfl/rbt3 和 bert-base-chinese
# 我们将使用 hfl/rbt3 作为默认模型
MODEL_CHECKPOINT = "hfl/rbt3"

# !!重要提示!!
# 在运行训练之前，请务必将此处的 "YourUsername" 替换为您的Hugging Face用户名
# 例如: HUB_MODEL_ID = "john-doe/rbt3-chn-senti-corp"
HUB_MODEL_ID = "gzh6/rbt3-chn-senti-corp"

# 训练过程中的数据处理配置
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
MAX_LENGTH = 128

# 训练参数
TRAINING_OUTPUT_DIR = "runs/training"       # 训练过程中的日志、权重文件、checkpoint等的输出目录
LEARNING_RATE = 2e-5
PER_DEVICE_TRAIN_BATCH_SIZE = 16
PER_DEVICE_EVAL_BATCH_SIZE = 16
NUM_TRAIN_EPOCHS = 3
WEIGHT_DECAY = 0.01             # 权重衰减，用于防止过拟合
METRIC_NAME = "accuracy"        # 评估指标为准确率
LOGGING_STEPS = 100             # 每个LOGGING_STEPS步长打印一次日志
EVALUATION_STRATEGY = "epoch"   # 每个epoch结束后评估模型
SAVE_STRATEGY = "epoch"         # 每个epoch结束后保存模型
LOAD_BEST_MODEL_AT_END = True   # 训练完成后加载最佳模型
PUSH_TO_HUB = True             # 是否将训练好的模型上传到Hugging Face Hub
# Gradio 应用配置
GRADIO_APP_TITLE = "中文电商评论情感分析器"
GRADIO_APP_DESCRIPTION = "一个基于bert-base-chinese微调的中文情感分析模型，用于分析电商评论是正面还是负面。"
GRADIO_SERVER_PORT = 7860
GRADIO_APP_DESCRIPTION = "一个基于rbt3微调的模型。输入一段评论，模型将预测其情感倾向（POSITIVE/NEGATIVE）。"
GRADIO_EXAMPLES = [
    ["这家餐厅的菜品味道真是太棒了，服务也很好！"],
    ["等了两个小时才上菜，体验非常糟糕。"],
    ["虽然价格有点贵，但物有所值。"],
]