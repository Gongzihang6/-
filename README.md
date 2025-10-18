## 01-基础理论与微调实践
### Transformer原理
- Transformer工作原理
- 自注意力机制
- 多头自注意力机制
- 核心论文《Attention Is All You Need》
### 预训练模型
- BERT模型结构
- GPT系列模型结构
### 核心框架
- PyTorch框架
- Hugging Face Transformers库
- Hugging Face生态
- 模型加载
- Tokenization流程
- 输入输出流程
### 模型微调技术
- Prompt Engineering
- LoRA (Low-Rank Adaptation)
- Prefix-tuning
- P-Tuning
- QLoRA
- RLHF (基于人类反馈的强化学习)
- 核心论文《LoRA: Low-Rank Adaptation of LLMs》

## 02-检索增强生成与向量数据库
### RAG原理
- 外部知识库结合
- 语义检索流程
- RAG提升模型表现
- RAG基本模式
### 文本嵌入技术
- Sentence Transformers
- 文档向量生成
### 向量数据库
- Milvus
- Pinecone
- Chroma
- 向量索引构建
### RAG框架与工具
- LangChain
- LlamaIndex
- 链式检索
- Context加载

## 03-智能体与多步骤应用
### 智能体(Agent)设计模式
- 多步任务规划
- 自我反思 (Self-Reflect)
- 行动观测反馈
### Agent框架
- LangChain Agents
- LlamaIndex Agenting
- Dify框架
- smolAgents
- LangGraph
### 工具调用
- 外部工具集成
- API调用
- Function Calling原理
- Function Calling微调优化
### 对话管理
- 对话内存管理
- 多轮交互机制

## 04-模型部署优化与产品化
### 模型压缩与量化
- 模型剪枝
- 模型蒸馏
- INT8/INT4量化
- FP8量化
### 推理加速
- 加速算子 (FlashAttention)
- 硬件加速 (GPU/多卡并行)
- 显存优化
- 高并发与低延迟设计
- 批量推理
- 异步请求
### 推理服务框架
- vLLM
- TensorRT
- ONNX Runtime
- NVIDIA Triton Server
- Hugging Face Accelerate
### MLOps与CI/CD
- GitHub Actions
- GitLab CI
- DockerHub
- Kubernetes部署实践
- 缓存策略
- 监控与日志

## 05-核心工程能力
### 编程语言
- Python
- C++/Java
### API服务开发
- FastAPI
- Flask
- RESTful接口设计
- Swagger API文档
### 容器化技术
- Docker
- Kubernetes
- Linux环境
### 工程化流程
- 算力管理
- 监控日志
- 模型版本管理
- 服务化部署
- 多租户管理