"""
Gradio 应用模块

该模块使用 Gradio 创建一个 Web 界面，用于与微调后的情感分析模型进行交互。
"""
import gradio as gr
import src.config as config
from src.predict import predict_sentiment
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"    # 禁用 Gradio 分析，以防止发送匿名使用数据
def sentiment_analysis_interface(text):
    """
    Gradio界面的主函数，接收文本输入并返回情感分析结果。

    Args:
        text (str): 用户输入的文本。

    Returns:
        tuple: 包含情感标签和置信度分数的元组。
    """
    # 调用我们重构后的预测函数
    result = predict_sentiment(text)
    
    if "error" in result:
        return result["error"], 0.0

    label = result["label"]
    score = result["score"]
    
    return label, score

# 创建 Gradio 界面
iface = gr.Interface(
    fn=sentiment_analysis_interface,
    inputs=gr.Textbox(lines=5, label="输入中文文本", placeholder="在这里输入您想要分析情感的句子..."),
    outputs=[
        gr.Label(label="情感标签"),
        gr.Number(label="置信度分数")
    ],
    title=config.GRADIO_APP_TITLE,
    description=config.GRADIO_APP_DESCRIPTION,
    examples=config.GRADIO_APP_EXAMPLES
)

def launch_app():
    """
    启动 Gradio 应用。
    """
    print("--- 正在启动 Gradio 应用... ---")
    # 启动应用，并设置为可公开访问
    iface.launch(server_name="0.0.0.0", server_port=config.GRADIO_SERVER_PORT, share=True)

if __name__ == '__main__':
    launch_app()