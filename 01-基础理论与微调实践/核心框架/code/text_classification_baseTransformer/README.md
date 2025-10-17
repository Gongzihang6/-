# 文本分类完整流水线（Transformers + PyTorch）

本项目根据“实践项目.md”的指导，构建一个端到端的文本分类解决方案，覆盖数据加载与探索、手动实现推理流水线、使用 Trainer 微调模型、与 Hugging Face `pipeline` 对比等关键环节。代码采用模块化与清晰目录结构，符合企业实践规范，便于学习与复用。

## 快速开始

- 创建并激活虚拟环境（示例）：
  - `python -m venv .venv`
  - `./.venv/Scripts/activate`（Windows）
- 安装依赖：
  - `pip install -r requirements.txt`
- 运行完整流程：
  - `python classification_pipeline.py`

可选参数：
- `--model_checkpoint` 默认 `distilbert-base-uncased`
- `--train_batch_size`、`--eval_batch_size` 默认 `8`
- `--epochs` 默认 `1`
- `--max_steps` 默认 `500`

输出目录与日志目录：
- 模型输出：`outputs/ag_news_classifier/`
- 训练日志：`logs/`

## Gradio 应用

本项目提供一个交互式 Gradio Web UI，用于实时测试微调后的模型。

- **启动应用**：
  ```bash
  python app.py
  ```
- **功能**：
  - 自动加载 `./outputs/ag_news_classifier/best_model` 或最新的 checkpoint。
  - 支持在界面中手动指定其他模型路径并加载。
  - 输入文本，实时查看分类结果和各类别置信度。
  - 界面美观，提供良好的用户体验。

- **可选参数**：
  - `--model_path`：指定初始加载的模型路径。
  - `--share`：生成一个公开的分享链接。


## 项目结构

- `classification_pipeline.py` 主脚本，串联所有步骤并打印关键结果
- `src/`
  - `data.py` 数据集加载、探索、测试样本准备与标签映射
  - `models.py` 加载分词器与分类模型的封装
  - `infer.py` 手动实现推理流水线（Tokenization、前向传播、后处理）
  - `train.py` `Trainer` 训练流程、评估指标、模型保存与加载
  - `pipeline_compare.py` 使用 `pipeline` 的一行式推理与格式化输出
  - `utils.py` 设备选择、随机种子、目录与通用工具函数
- `requirements.txt` 项目依赖
- `README.md` 使用说明与项目总结
- `.gitignore` 忽略输出与缓存

## 项目总结

在该项目中你将：
- 使用 `datasets` 加载并探索 `AG News` 数据集
- 手动实现文本分类的核心步骤：`tokenization` → `forward(logits)` → `softmax/argmax` → 标签映射
- 配置 `TrainingArguments` 与 `Trainer` 微调 `distilbert-base-uncased` 模型
- 对比手动流程与 `pipeline` 的封装便利性与适用场景

## 核心知识点收获

- `logits`：模型未归一化的原始分数
- `softmax`：将 `logits` 转换为概率分布
- `attention_mask`：指示哪些位置为真实 token，哪些为 padding，用于掩码注意力计算
- 完整数据流：原始字符串 → 分词与编码（`input_ids`, `attention_mask`）→ 模型前向（`logits`）→ 概率与类别（`softmax`, `argmax`）
- 微调必要性：预训练模型具备通用语言理解能力，但未针对具体任务参数化；在特定任务上微调能显著提升准确率

## 优缺点分析

- 手动实现
  - 优点：可控性强、理解深入、易于定制每一环节
  - 缺点：代码量大、维护成本高、易犯错
- 高级 `pipeline`
  - 优点：快速、简洁、稳定；适合原型与生产中的简单场景
  - 缺点：灵活性较低、内部逻辑不透明、复杂定制受限

## 备注与实践建议

- 若显存有限（如 GTX 1650 Ti），可将批大小下调至 `2` 或 `4`
- 为确保能加载“最佳模型”，训练中设置了 `load_best_model_at_end=True`；如因步数限制未产生最佳检查点，代码会回退加载输出目录下模型
- 你可以在 `train.py` 中调整 `TrainingArguments`，例如改为按步评估与保存（`evaluation_strategy="steps"`，`eval_steps`/`save_steps`）以适配更快的实验节奏