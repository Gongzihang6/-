# 中文情感分析（ChnSentiCorp + bert-base-chinese）

本项目实现一个端到端的中文情感分析工作流：数据加载与预处理、模型训练与评估、推理与Gradio应用。项目结构规范清晰，便于扩展与复用。

## 项目结构

```
sentiment_chn/
├── app.py                 # Gradio 应用（本地模型推理）
├── main.py                # 主训练与评估脚本
├── README.md              # 项目说明与使用指引
├── requirements.txt       # 依赖列表
└── src/
    ├── __init__.py
    ├── data.py            # 数据加载与预处理
    ├── metrics.py         # 评估指标计算
    ├── models.py          # 模型与分词器加载
    └── training.py        # 训练参数与Trainer构建
```

## 环境准备

- Python 3.9+
- 已安装 GPU（可选，CPU 亦可运行）

安装依赖：

```
pip install -r requirements.txt
```

## 训练与评估

运行主脚本（默认使用 `bert-base-chinese` 与 `seamew/ChnSentiCorp`，选取 5000/1000 子集以快速训练）：

```
python main.py
```

脚本会：
- 从 Hub 加载数据集并预处理（分词、截断、重命名标签列）
- 构建模型与 Trainer，进行训练
- 在评估集上计算准确率，并保存模型到 `outputs/sentiment_bert_chn/best_model`

可选参数（见 `main.py` 顶部常量与 argparse）：
- `--epochs` 训练轮数（默认 1，示例可改为 3）
- `--train_size`、`--eval_size` 用于快速实验的子集大小
- `--output_dir` 模型输出目录
- `--push_to_hub` 是否尝试推送模型到 Hugging Face Hub（需登录）
- `--hub_model_id` 推送到 Hub 的仓库名（如 `YourUsername/rbt3-chn-senti-corp`）

> 注意：为兼容当前 `transformers` 版本，本项目未在 `TrainingArguments` 中设置 `evaluation_strategy` / `save_strategy` / `load_best_model_at_end`，而改为显式调用 `trainer.evaluate()` 并保存当前模型。

### 数据集回退策略

- 某些环境下 `seamew/ChnSentiCorp` 的加载脚本会访问 Google Drive，可能因网络限制导致下载失败。
- 项目已在 `src/data.py` 中实现回退：若远程数据加载失败，会自动构建一个轻量级的中文情感合成数据集（包含正负样本，模板生成），以保证训练流程不中断。
- 该回退数据集仅用于演示与联调，建议在网络畅通时使用原始数据集或替换为其他可访问的中文情感数据集进行正式训练。

## 本地推理（pipeline）

训练完成后，可使用 pipeline 对本地保存的模型进行推理：

```
python -c "from transformers import pipeline; clf=pipeline('sentiment-analysis', model='outputs/sentiment_bert_chn/best_model'); print(clf(['这家餐厅很好！','体验很差']))"
``;

## Gradio 应用

启动本地 Gradio 应用（默认加载 `outputs/sentiment_bert_chn/best_model`）：

```
python app.py
```

应用会在浏览器打开（默认端口 `7861`）。你可以在界面中修改模型路径并重新加载。

## 推送到 Hugging Face Hub（可选）

1. 注册并登录：
```
huggingface-cli login
```
2. 训练时设置 `--push_to_hub --hub_model_id YourUsername/rbt3-chn-senti-corp`
3. 或在训练结束后调用 `trainer.push_to_hub()`（`main.py` 中已示例）

## 参考与扩展

- 数据集：`seamew/ChnSentiCorp`
- 模型：`bert-base-chinese`
- 可尝试替换为其他中文模型，并比较效果