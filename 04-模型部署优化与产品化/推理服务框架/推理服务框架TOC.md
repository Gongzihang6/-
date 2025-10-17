# 推理服务框架 Table of Contents

| 主题 | 描述 |
| --- | --- |
| [vLLM](./vLLM.md) | 介绍vLLM框架，其核心技术PagedAttention，以及如何通过连续批处理实现高吞吐量LLM推理服务。 |
| [TensorRT](./TensorRT.md) | 详解NVIDIA TensorRT及其针对LLM的扩展TensorRT-LLM，重点介绍其图优化、量化和内核融合等加速技术。 |
| [NVIDIA Triton Server](./NVIDIA%20Triton%20Server.md) | 探讨Triton推理服务器的功能，如多模型、多框架支持、动态批处理，以及它如何与TensorRT-LLM后端集成。 |
| [ONNX Runtime](./ONNX%20Runtime.md) | 介绍ONNX Runtime作为跨平台推理引擎的优势，及其如何通过执行提供程序（EP）在不同硬件上加速LLM。 |
| [Hugging Face Accelerate](./Hugging%20Face%20Accelerate.md) | 阐述Accelerate库如何简化PyTorch的分布式训练和推理，实现代码在不同硬件环境下的无缝迁移。 |