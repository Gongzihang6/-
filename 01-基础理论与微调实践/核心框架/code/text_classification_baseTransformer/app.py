import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import argparse
import os

from src.utils import get_device, DEFAULT_OUTPUT_DIR
from src.infer import tokenize_texts, get_model_predictions, post_process_results

# --- 1. 全局变量和模型加载 ---

# 设备选择
DEVICE = get_device()
MODEL = None
TOKENIZER = None
ID2LABEL = None

def load_model_and_tokenizer(model_path):
    """加载指定路径的模型和Tokenizer"""
    global MODEL, TOKENIZER, ID2LABEL
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型目录不存在: {model_path}。请先运行 classification_pipeline.py --do_train 来训练和保存模型。")

    print(f"--- 从 '{model_path}' 加载模型和Tokenizer ---")
    try:
        MODEL = AutoModelForSequenceClassification.from_pretrained(model_path)
        TOKENIZER = AutoTokenizer.from_pretrained(model_path)
        MODEL.to(DEVICE)
        MODEL.eval()  # 设置为评估模式
        ID2LABEL = MODEL.config.id2label
        print("--- 模型和Tokenizer加载成功 ---")
        return True, f"模型加载成功: {model_path}"
    except Exception as e:
        print(f"--- 模型加载失败: {e} ---")
        return False, f"模型加载失败: {e}"

# --- 2. 核心推理功能 ---

def classify_text(text):
    """
    对单条文本进行分类，并返回格式化的结果。
    """
    if not MODEL or not TOKENIZER:
        return "模型未加载，请先在侧边栏加载模型。", None

    if not text.strip():
        return "请输入有效文本。", None

    # 手动推理流水线
    tokenized_inputs = tokenize_texts([text], TOKENIZER)
    logits = get_model_predictions(tokenized_inputs, MODEL, DEVICE)
    
    # 后处理，获取概率和标签
    print("3. 开始结果后处理...")
    probabilities = torch.softmax(logits, dim=-1)
    
    # 将概率和标签ID准备好用于输出
    confidences = {ID2LABEL[i]: float(prob) for i, prob in enumerate(probabilities[0])}
    print("后处理完成。")
    
    # 按置信度降序排序
    sorted_confidences = sorted(confidences.items(), key=lambda item: item[1], reverse=True)
    
    # 返回最高置信度的标签和完整的置信度字典
    return sorted_confidences[0][0], {label: conf for label, conf in sorted_confidences}

# --- 3. Gradio 界面构建 ---

def create_gradio_app(initial_model_path):
    """
    创建并返回Gradio应用。
    """
    with gr.Blocks(
        theme=gr.themes.Soft(
            primary_hue="blue", 
            secondary_hue="sky",
            neutral_hue="slate",
            font=(gr.themes.GoogleFont("Readex Pro"), "ui-sans-serif", "system-ui", "sans-serif"),
        ),
        title="文本分类器",
    ) as app:
        
        gr.Markdown(
            """
            # 文本分类器
            欢迎使用基于 Hugging Face Transformers 构建的文本分类器。
            在下方输入文本，模型将预测其所属类别（如体育、科技、商业等）。
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                # 输入组件
                text_input = gr.Textbox(
                    lines=8,
                    label="输入新闻文本",
                    placeholder="例如: 'The new iPhone just launched with a stunning camera and A18 Bionic chip...'",
                )
                submit_btn = gr.Button("进行分类", variant="primary")

            with gr.Column(scale=1):
                # 输出组件
                label_output = gr.Label(label="预测结果")
                # 动态解释/置信度
                interpretation_output = gr.Markdown("### 置信度分布")
                confidences_output = gr.Label(label="各类别置信度")

        with gr.Accordion("高级选项与模型管理", open=False):
            with gr.Row():
                model_path_input = gr.Textbox(
                    label="模型路径",
                    value=initial_model_path,
                    placeholder="输入微调后模型的路径, 例如: ./outputs/ag_news_classifier/best_model",
                )
                load_model_btn = gr.Button("加载模型")
            
            status_output = gr.Markdown(value="*等待加载模型...*")

        # --- 4. 事件处理 ---
        
        def load_model_wrapper(path):
            """Gradio按钮的包装函数"""
            success, message = load_model_and_tokenizer(path)
            return f"**状态:** {message}"

        def classify_wrapper(text):
            """分类按钮的包装函数"""
            prediction, confidences = classify_text(text)
            return prediction, confidences

        # 绑定事件
        load_model_btn.click(
            fn=load_model_wrapper,
            inputs=[model_path_input],
            outputs=[status_output]
        )
        
        submit_btn.click(
            fn=classify_wrapper,
            inputs=[text_input],
            outputs=[label_output, confidences_output],
        )
        
        # 页面加载时自动加载初始模型
        app.load(
            fn=load_model_wrapper,
            inputs=[model_path_input],
            outputs=[status_output]
        )

    return app

# --- 5. 主程序入口 ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动文本分类Gradio应用")
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(DEFAULT_OUTPUT_DIR, "best_model"),
        help=f"微调后模型的路径。默认为: {os.path.join(DEFAULT_OUTPUT_DIR, 'best_model')}"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="是否创建公开分享链接"
    )
    args = parser.parse_args()

    # 检查默认路径下的best_model是否存在，如果不存在，则尝试使用checkpoint
    if not os.path.exists(args.model_path):
        print(f"警告: 在 '{args.model_path}' 未找到 'best_model'。")
        # 尝试寻找最新的checkpoint
        if os.path.exists(DEFAULT_OUTPUT_DIR):
            checkpoints = [d for d in os.listdir(DEFAULT_OUTPUT_DIR) if d.startswith("checkpoint-")]
            if checkpoints:
                latest_checkpoint = max(checkpoints, key=lambda d: int(d.split('-')[1]))
                args.model_path = os.path.join(DEFAULT_OUTPUT_DIR, latest_checkpoint)
                print(f"自动回退到最新的检查点: '{args.model_path}'")

    gradio_app = create_gradio_app(args.model_path)
    gradio_app.launch(share=args.share)