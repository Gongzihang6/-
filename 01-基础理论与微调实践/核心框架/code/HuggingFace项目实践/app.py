import gradio as gr
from transformers import pipeline
from pathlib import Path
from typing import Optional


DEFAULT_MODEL_PATH = Path("outputs/sentiment_bert_chn/best_model")


def make_classifier(model_path: Optional[str] = None):
    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    return pipeline("sentiment-analysis", model=str(path))


classifier = make_classifier()


def predict_sentiment(text: str) -> dict:
    if not text.strip():
        return {"ERROR": 0.0}
    result = classifier([text])[0]
    # 返回标签与置信度
    return {result["label"]: float(result["score"])}


def reload_model(model_path: str):
    global classifier
    classifier = make_classifier(model_path)
    return f"模型已加载：{model_path}" if model_path else f"模型已加载：{DEFAULT_MODEL_PATH}"


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 中文电商评论情感分析器\n输入一段中文文本，模型将预测其情感倾向（POSITIVE/NEGATIVE）。")

    with gr.Row():
        inp = gr.Textbox(lines=3, label="输入文本", placeholder="在这里输入中文评论...")
        out = gr.Label(num_top_classes=2, label="预测结果与置信度")

    btn = gr.Button("预测")
    btn.click(predict_sentiment, inputs=inp, outputs=out)

    with gr.Accordion("高级选项", open=False):
        model_path_tb = gr.Textbox(value=str(DEFAULT_MODEL_PATH), label="模型路径")
        status = gr.Textbox(label="模型加载状态", interactive=False)
        load_btn = gr.Button("加载模型")
        load_btn.click(reload_model, inputs=model_path_tb, outputs=status)

if __name__ == "__main__":
    demo.launch(server_port=7861)