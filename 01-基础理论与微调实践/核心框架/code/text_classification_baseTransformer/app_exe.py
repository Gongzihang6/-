import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import argparse
import os

from src.utils import get_device, DEFAULT_OUTPUT_DIR
from src.infer import tokenize_texts, get_model_predictions, post_process_results

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
# --- 1. 全局变量和模型加载 ---

# 设置全局遍历，用于存储模型、Tokenizer和标签映射，避免每次推理都加载模型
DEVICE = get_device()   # 获取当前设备（GPU或CPU），优先使用GPU
MODEL = None            # 模型对象，用于存储加载的模型
TOKENIZER = None        # Tokenizer对象，用于文本 tokenization
ID2LABEL = None         # 标签ID到标签名称的映射，用于后处理


# PyInstaller 路径处理函数
def resource_path(relative_path):
    """ Get absolute path to resource, works for dev and for PyInstaller """
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        # Fallback to current directory for development mode
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def load_model_and_tokenizer(model_path):
    """加载指定路径的模型和Tokenizer"""
    global MODEL, TOKENIZER, ID2LABEL   # 声明前面设置的全局变量，用于存储加载的模型、Tokenizer和标签映射
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型目录不存在: {model_path}。请先运行 classification_pipeline.py 来训练和保存模型。")

    print(f"--- 从 '{model_path}' 加载模型和Tokenizer ---")
    try:
        MODEL = AutoModelForSequenceClassification.from_pretrained(model_path)  # 会智能从路径下寻找config.json和model.safetensors文件
        TOKENIZER = AutoTokenizer.from_pretrained(model_path)   # 会智能从路径下寻找tokenizer_config.json和vocab.txt等文件
        MODEL.to(DEVICE)    # 将模型移动到指定设备（GPU或CPU）
        MODEL.eval()  # 设置为评估模式
        ID2LABEL = MODEL.config.id2label        # 从模型配置中获取标签ID到标签名称的映射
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
    tokenized_inputs = tokenize_texts(TOKENIZER, [text])
    logits = get_model_predictions(MODEL, DEVICE, tokenized_inputs)
    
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
        theme=gr.themes.Soft(   # 使用Soft主题，自定义颜色方案
            primary_hue="blue", 
            secondary_hue="sky",
            neutral_hue="slate",
            font=(gr.themes.GoogleFont("Readex Pro"), "ui-sans-serif", "system-ui", "sans-serif"),
        ),
        title="文本分类器",
    ) as app:
        
        gr.Markdown(    # 在界面上显示格式化的文本（标题、说明等），支持 Markdown 语法
            """
            # 文本分类器
            欢迎使用基于 Hugging Face Transformers 构建的文本分类器。
            在下方输入文本，模型将预测其所属类别（如体育、科技、商业等）。
            """
        )

        with gr.Row():  # Row 将其内部组件水平排列，Column 将它们垂直排列。scale 参数可以控制列的相对宽度。
            with gr.Column(scale=2):
                # 输入组件
                text_input = gr.Textbox(    # 创建一个多行文本输入框，用于接收用户输入的文本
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

        with gr.Accordion("高级选项与模型管理", open=False):    # 创建一个可折叠的手风琴组件，用于放置不常用的“高级选项”，使主界面更简洁
            # 使用 gr.Row 嵌套 gr.Column 来更精细地控制布局
            with gr.Row():
                # 1. 将文本框放在一个占比较大的列中
                with gr.Column(scale=1):  # scale=4 表示它占据 4/5 的宽度
                    model_path_input = gr.Textbox(
                        label="模型路径",
                        value=initial_model_path,
                        placeholder="输入微调后模型的路径, 例如: ./outputs/ag_news_classifier/best_model",
                        lines=4,  # 关键改动(1): 增加文本框的行数来增大高度
                    )
                # 2. 将按钮放在一个占比较小的列中
                with gr.Column(scale=1, min_width=120): # scale=1 表示它占据 1/5 的宽度
                    load_model_btn = gr.Button(     # 创建一个按钮。variant="primary" 使其样式更醒目。
                        "加载模型",
                        size='sm',  # 关键改动(2): 将按钮尺寸设置为 'small'
                    )
            
            status_output = gr.Markdown(value="*等待加载模型...*")

        # --- 4. 事件处理 ---
        # 定义包装函数。这些函数的作用是适配 Gradio 的事件监听器 `fn` 参数的输入输出格式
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
            fn=load_model_wrapper,          # 指定当按钮被点击时，要调用的函数
            inputs=[model_path_input],      # 指定 `fn` 函数的输入来自于 `model_path_input` 组件的值
            outputs=[status_output]
        )
        
        submit_btn.click(
            fn=classify_wrapper,            # 指定当按钮被点击时，要调用的函数
            inputs=[text_input],            # 指定 `fn` 函数的输入来自于 `text_input` 组件的值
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
    # 1. 重新定义模型的默认路径
    # 假设你的 DEFAULT_OUTPUT_DIR 值为 'outputs/ag_news_classifier'
    DEFAULT_MODEL_PATH = os.path.join("outputs", "ag_news_classifier", "best_model")

    parser = argparse.ArgumentParser(description="启动文本分类Gradio应用")
    parser.add_argument(
        "--model_path",
        type=str,
        # 2. 在这里使用 resource_path 来获取打包后的绝对路径
        default=resource_path(DEFAULT_MODEL_PATH), 
        help=f"微调后模型的路径。默认为: {DEFAULT_MODEL_PATH}"
    )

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
        default=False,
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