# vLLM：为LLM推理带来极致吞吐量

vLLM是一个为大型语言模型（LLM）推理服务设计的高性能开源库。它的核心目标是显著提升LLM服务的吞吐量，同时保持较低的延迟。凭借其创新的核心技术——**PagedAttention**，vLLM已经成为业界部署LLM推理服务的首选框架之一。

## 1. 核心问题：传统推理服务的瓶颈

传统的LLM推理服务（如Hugging Face的`generate`方法）在处理并发请求时效率低下，主要瓶颈在于**显存管理**，尤其是对**KV缓存**的管理：

-   **显存预分配**: 系统需要为请求可能生成的最大长度序列预先分配一块连续的显存来存储KV缓存。这导致了巨大的浪费，因为大部分序列远未达到最大长度。
-   **显存碎片化**: 不同长度的序列会导致显存中出现大量无法被新请求利用的、不连续的小碎片。
-   **低GPU利用率**: 由于上述显存问题，系统无法将GPU的计算能力“喂饱”，大部分时间GPU都在等待数据，导致吞吐量低下。

## 2. vLLM的核心技术：PagedAttention

PagedAttention是vLLM的灵魂，它借鉴了操作系统中**虚拟内存**和**分页（Paging）**的核心思想来解决KV缓存的管理难题。

-   **核心思想**: vLLM不再为每个序列分配连续的显存空间。相反，它将每个序列的KV缓存分割成固定大小的“块”（Block）。这些块在物理显存中可以不连续存储。vLLM维护一个“块表”，用于记录逻辑块到物理块的映射关系。

-   **工作原理**:
    1.  **块化存储**: 将GPU显存划分为统一大小的物理块。
    2.  **按需分配**: 当需要为序列生成新的token时，vLLM会按需分配一个新的物理块来存储新生成的KV对，并在块表中更新映射。
    3.  **高效共享**: 对于并行处理的多个请求（例如，使用相同前缀的多个beam search分支），它们可以共享相同的逻辑块，而无需复制KV缓存内容。vLLM只需通过写时复制（Copy-on-Write）机制，在需要修改时才为特定请求创建新的块副本。

-   **带来的优势**:
    -   **接近零的显存浪费**: 显存利用率可以达到90%以上，因为没有了内部碎片和过量预留。
    -   **高吞吐量**: 由于显存效率极高，vLLM可以在GPU上同时处理更多的请求，实现比传统框架高出数倍甚至一个数量级的吞吐量。
    -   **灵活的内存管理**: 复杂的采样算法（如并行采样、beam search）可以被高效实现，因为它们对内存的操作（如添加、删除、复制）变得非常轻量。

## 3. 连续批处理 (Continuous Batching)

基于PagedAttention，vLLM实现了一个高效的**连续批处理**调度器。

-   **动态调度**: 请求可以动态地进入和退出批次。一旦某个请求完成，它占用的物理块会立即被释放，并可以被等待队列中的新请求使用。这确保了GPU总是在处理尽可能大的批次，从而最大化了利用率。

## 4. 如何使用vLLM

vLLM提供了非常简洁的Python API，可以轻松地替换Hugging Face的推理流程。

### 快速上手示例

```python
from vllm import LLM, SamplingParams

# 定义模型和采样参数
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# 初始化vLLM引擎
# tensor_parallel_size可以指定使用的GPU数量，实现张量并行
llm = LLM(model="facebook/opt-125m", tensor_parallel_size=1)

# 生成文本
outputs = llm.generate(prompts, sampling_params)

# 打印结果
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated: {generated_text!r}")
```

### 部署为API服务器

vLLM内置了一个兼容OpenAI API规范的HTTP服务器，可以一键启动。

```bash
python -m vllm.entrypoints.openai.api_server \
    --model facebook/opt-125m \
    --chat-template-name chatml
```

启动后，你就可以像调用OpenAI的API一样，向`http://localhost:8000/v1/completions`或`http://localhost:8000/v1/chat/completions`发送请求。

## 5. 总结

vLLM通过其革命性的PagedAttention技术，从根本上解决了LLM推理中的显存管理瓶颈。它将复杂的底层优化封装在简洁的API之后，使得开发者可以轻松地获得极致的推理吞吐量。对于任何需要部署生产级LLM服务的场景，vLLM都是一个值得优先考虑的强大工具。