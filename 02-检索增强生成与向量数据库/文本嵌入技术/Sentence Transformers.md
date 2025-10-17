# Sentence Transformers

## 1. 核心概念定义

**Sentence Transformers** 是一个基于PyTorch和Hugging Face Transformers构建的Python框架，专门用于计算**句子、段落和图片的高质量嵌入（Embeddings）**。它的核心目标是提供一种简单有效的方法，将文本片段映射到固定长度、且语义丰富的向量空间中，使得语义上相似的句子在向量空间中的距离也更近。

传统的BERT等模型虽然强大，但其原始输出并不直接适合用于无监督的语义相似度比较（如余弦相似度）。直接取`[CLS]` token的输出或对所有token输出进行平均（mean-pooling）的效果往往不佳。Sentence Transformers通过特定的**孪生网络（Siamese Network）** 或 **三元组网络（Triplet Network）** 结构对预训练的Transformer模型进行微调，使其专门优化于生成语义向量。

这个库已经成为RAG、语义搜索、聚类等任务中生成文本嵌入的事实标准工具。

## 2. 核心思想与网络结构

Sentence Transformers的核心思想是在预训练模型（如BERT, RoBERTa）之上，增加一个**池化层（Pooling Layer）**，并将整个网络在一个大规模的、包含句子对的数据集上进行微调。

### 2.1. 池化策略 (Pooling Strategy)

Transformer模型会为输入文本中的每个token都生成一个输出向量。为了得到代表整个句子的单一向量（句子嵌入），必须对这些token向量进行聚合。Sentence Transformers实现了多种池化策略，其中最常用和效果最好的是：
-   **MEAN Pooling**: 对所有输出token向量取平均值。这是默认且最常用的策略。
-   **MAX Pooling**: 在所有token向量的每个维度上取最大值。
-   **CLS Pooling**: 直接使用`[CLS]` token对应的输出向量。

### 2.2. 孪生网络结构 (Siamese Network)

这是最经典的微调结构。训练时，一个句子对（Sentence A, Sentence B）会被分别输入到两个**权重共享**的Transformer模型中（实际上是同一个模型计算两次），得到两个句子的嵌入向量`u`和`v`。然后，根据任务的不同，计算这两个向量的相似度，并与真实的标签进行比较，从而计算损失并更新模型权重。

![Siamese Network](https://www.sbert.net/docs/images/siamese_network.png)
*(图片来源: Sentence Transformers官方文档)*

-   **目标函数**: 可以是分类目标（预测句子对是“相关”还是“不相关”），也可以是回归目标（预测句子对的语义相似度得分，如0到1之间）。

通过这种方式，模型被“教会”了如何将语义相似的句子映射到向量空间中的邻近位置。

## 3. 关键优势

-   **高质量的嵌入**: 经过专门微调，其生成的嵌入在语义相似度计算任务上的表现远超直接使用BERT的`[CLS]`向量。
-   **简单易用的API**: 只需两行代码，就可以加载一个预训练模型并将句子转换为向量。
-   **丰富的预训练模型**: 提供了超过100种不同语言、不同性能和尺寸的预训练模型。这些模型可以直接在[Hugging Face Hub](https://huggingface.co/models?library=sentence-transformers)上找到。
    -   `all-MiniLM-L6-v2`: 一个非常流行的小尺寸、高效率模型，性能均衡。
    -   `all-mpnet-base-v2`: 性能最好的全能模型之一。
    -   `multi-qa-mpnet-base-dot-v1`: 专门为问答/搜索任务优化，使用点积（dot-product）作为相似度度量。
-   **高效性**: 经过优化，编码速度非常快，能够轻松处理百万级别的文档。
-   **灵活性**: 支持在自定义数据上轻松地微调模型，以适应特定领域的需求。

## 4. 基本用法代码示例

```python
from sentence_transformers import SentenceTransformer, util

# 1. 加载一个预训练好的模型
# 模型会自动从Hugging Face Hub下载并缓存
model = SentenceTransformer('all-MiniLM-L6-v2')

# 我们的句子语料库
sentences = [
    'A man is eating food.',
    'A man is eating a piece of bread.',
    'The girl is carrying a baby.',
    'A man is riding a horse.',
    'A woman is playing violin.',
    'Two men pushed carts through the woods.',
    'A man is riding a white horse on an enclosed ground.',
    'A monkey is playing drums.',
    'A cheetah is running behind its prey.'
]

# 2. 对所有句子进行编码，生成嵌入向量
# embeddings是一个numpy数组，每行是一个句子的向量
embeddings = model.encode(sentences)

# 打印第一个句子的嵌入向量及其维度
print(f"Sentence: {sentences[0]}")
print(f"Embedding shape: {embeddings[0].shape}")
# print(embeddings[0])

# 3. 计算句子对之间的余弦相似度
sentence1 = 'A man is eating a piece of bread.'
sentence2 = 'A man is eating food.'

emb1 = model.encode(sentence1)
emb2 = model.encode(sentence2)

cosine_score = util.cos_sim(emb1, emb2)
print(f"\nSimilarity between '{sentence1}' and '{sentence2}': {cosine_score.item():.4f}")

# 4. 进行语义搜索
# 假设我们有一个查询，想在语料库中找到最相似的句子
query = 'A man is riding an animal.'
query_embedding = model.encode(query)

# 使用util.semantic_search执行搜索，它会计算余弦相似度并排序
# top_k指定返回最相似的k个结果
hits = util.semantic_search(query_embedding, embeddings, top_k=2)

# hits是一个列表的列表，因为可以同时搜索多个查询
hits = hits[0]  # Get the hits for the first query

print("\nTop 2 most similar sentences in corpus:")
for hit in hits:
    print(f"  - {sentences[hit['corpus_id']]} (Score: {hit['score']:.4f})")

```

## 5. 在RAG中的应用

Sentence Transformers是RAG流程中**“嵌入（Embedding）”** 阶段的核心工具。无论是离线的文档索引过程，还是在线的查询过程，都依赖它来生成高质量的向量表示。

-   **离线索引 (Offline Indexing)**: 
    1.  读取所有待索引的文档块（Document Chunks）。
    2.  使用`SentenceTransformer`模型将每个文档块编码成一个向量。
    3.  将这些向量连同其ID和元数据一起存储到向量数据库（如Chroma, Milvus）中。

-   **在线查询 (Online Querying)**:
    1.  接收用户的自然语言查询。
    2.  使用**同一个**`SentenceTransformer`模型将查询文本编码成一个向量。
    3.  将这个查询向量发送给向量数据库，执行ANN搜索，找回最相似的文档块。

选择一个合适的Sentence Transformer模型对RAG系统的最终性能至关重要。需要考虑的因素包括：模型的性能（在相关基准上的评分）、尺寸（影响内存占用和速度）、以及它是否针对特定任务（如问答）进行了优化。

## 6. 总结

Sentence Transformers库极大地简化了生成和使用高质量文本嵌入的过程。它通过巧妙的**孪生网络微调**，解决了原生Transformer模型不适合语义搜索的问题。凭借其**易用性、高效性和丰富的预训练模型生态**，Sentence Transformers已经成为任何希望利用向量嵌入技术来理解和处理文本的AI开发者不可或缺的工具，尤其是在构建先进的RAG和语义搜索系统时。