# Tokenization (分词) 流程

## 1. 核心概念定义

**Tokenization** 是自然语言处理（NLP）中的一个基础且关键的预处理步骤。它的核心任务是将原始的、非结构化的文本字符串分解成一系列更小的、标准化的单元，这些单元被称为**“Tokens”**（标记）。这些Tokens可以是单词、子词（subwords）甚至是单个字符，它们构成了模型能够理解和处理的词汇表（Vocabulary）的基础。

对于Transformer等现代语言模型而言，Tokenization不仅仅是简单地用空格分割单词。它是一个复杂的过程，旨在解决词汇表规模、未登录词（Out-of-Vocabulary, OOV）以及单词形态变化等问题。最终，每个Token都会被映射到一个唯一的整数ID，这个ID序列才是模型真正的输入。

## 2. 技术原理详解

现代NLP模型的Tokenization流程通常包含三个主要阶段：

1.  **规范化 (Normalization)**: 对原始文本进行清理和标准化，为后续处理做准备。常见操作包括：
    *   转换为小写 (`lowercasing`)。
    *   去除多余的空格。
    *   处理Unicode字符，例如将重音符号与字母分离（NFD规范化）。
    *   去除HTML标签等。

2.  **预分词 (Pre-tokenization)**: 将规范化后的文本分割成初步的“单词”或单元。最常见的方式是基于空格和标点符号进行分割。例如，`"Hello, world!"` 可能会被预分词为 `["Hello", ",", "world", "!"]`。

3.  **子词切分 (Subword Tokenization)**: 这是现代分词器的核心。预分词后的每个“单词”会被一个**子词算法**进一步切分成更小的单元。这样做的好处是巨大的：
    *   **有效控制词汇表大小**: 通过共享子词，可以避免为每个单词（特别是罕见词）都创建一个独立的Token，从而将词汇表大小控制在合理范围内（通常是3万到10万）。
    *   **解决OOV问题**: 任何未见过的单词理论上都可以由已知的子词组合而成。例如，即使“tokenization”不在词汇表中，也可以被切分为`["token", "##ization"]`，模型依然可以理解其含义。
    *   **处理词形变化**: 像 `run`, `running`, `ran` 这样的单词可以共享共同的子词 `run`，帮助模型理解它们之间的语义关联。

### 主流的子词切分算法

#### a. BPE (Byte-Pair Encoding)

BPE是一种基于数据压缩思想的贪心算法，被GPT系列模型广泛使用。

-   **训练过程**:
    1.  **初始化**: 词汇表只包含所有单个字符。
    2.  **迭代合并**: 在语料库上，统计所有相邻Token对的出现频率，找到频率最高的一对（例如 `'t'` 和 `'h'` 组成 `'th'`）。
    3.  将这个最高频的Token对合并成一个新的Token（`'th'`），并将其加入词汇表。
    4.  重复步骤2和3，直到达到预设的词汇表大小或迭代次数。
-   **分词过程**: 对于一个新单词，BPE会贪心地应用训练好的合并规则，将其切分成词汇表中最长的已知子词序列。

#### b. WordPiece

WordPiece与BPE非常相似，但合并标准略有不同。它被BERT系列模型所采用。

-   **合并标准**: WordPiece合并两个子词的标准是看合并后的新词在语料库中的**似然概率 (Likelihood)**是否最大化，而不仅仅是频率。它会选择能使语言模型概率提升最大的合并项。
-   **分词过程**: 对于一个单词，WordPiece会尝试找到一个子词切分方案，使得所有子词的似然概率之和最大。通常，它会贪心地从单词的开头开始，寻找词汇表中最长匹配的子词。在BERT中，非词首的子词通常会以`##`开头，例如 `tokenization` -> `["token", "##ization"]`。

#### c. Unigram

Unigram采取了一种与BPE和WordPiece不同的、基于概率的思路，被T5和ALBERT等模型使用。

-   **核心思想**: 它将子词切分视为一个概率问题。对于一个给定的单词，存在多种可能的切分方式，Unigram会保留所有可能性，并根据其在训练语料中学习到的概率来选择一种。
-   **训练过程**: 从一个非常大的初始词汇表（例如所有预分词后的单词和常见的子字符串）开始，使用期望最大化（EM）算法迭代地移除那些对整体语料库似然概率贡献最小的Token，直到词汇表达到目标大小。
-   **分词过程**: 对于一个新单词，Unigram会使用维特比算法（Viterbi algorithm）来找到概率最高的子词序列作为最终的切分结果。这意味着同一个单词在不同上下文中可能（虽然不常见）有不同的切分方式。

## 3. Tokenization流程中的特殊Tokens

为了让模型能够理解句子的结构和任务，分词器会在输入ID序列中添加一些特殊的Tokens：

-   `[CLS]` (Classification): 通常放在序列的开头，其对应的最终隐藏状态被用作整个序列的聚合表示，用于分类任务。
-   `[SEP]` (Separator): 用于分隔两个不同的句子或文本段。例如，在问答任务中，它被用来分隔问题和上下文。
-   `[PAD]` (Padding): 当处理一批（batch）长短不一的句子时，需要将所有句子填充到相同的长度。`[PAD]`就是用于填充的特殊Token。
-   `[UNK]` (Unknown): 尽管子词算法大大减少了OOV问题，但对于一些非常罕见的字符或符号，仍然可能出现未知情况。`[UNK]`用于表示这些未登录的Token。
-   `[MASK]`: 在掩码语言模型（MLM）任务（如BERT的预训练）中，用于替换被随机遮盖掉的Token。

## 4. 实践示例 (Hugging Face `tokenizers`)

Hugging Face的`tokenizers`库提供了这些主流算法的高效Rust实现，并有Python绑定。

```python
from transformers import AutoTokenizer

# 加载一个预训练的BERT分词器
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

text = "Tokenization is a key step."

# 1. 分词 (将文本转换为Tokens)
tokens = tokenizer.tokenize(text)
print(f"Tokens: {tokens}")
# 输出: Tokens: ['token', '##ization', 'is', 'a', 'key', 'step', '.']

# 2. 转换ID (将Tokens转换为整数ID)
input_ids = tokenizer.convert_tokens_to_ids(tokens)
print(f"Input IDs: {input_ids}")
# 输出: Input IDs: [19204, 3986, 2003, 1037, 3145, 3358, 1012]

# 3. 一步到位 (最常用的方法)
encoding = tokenizer(text)
print(f"Encoding: {encoding}")
# 输出: Encoding: {'input_ids': [101, 19204, 3986, 2003, 1037, 3145, 3358, 1012, 102], 'token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0], 'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1]}
# 注意: tokenizer() 会自动添加 [CLS] (101) 和 [SEP] (102) 等特殊Tokens

# 4. 解码 (将ID转换回文本)
decoded_text = tokenizer.decode(encoding["input_ids"])
print(f"Decoded Text: {decoded_text}")
# 输出: Decoded Text: [CLS] tokenization is a key step. [SEP]
```

## 5. 总结

Tokenization是连接人类语言和机器语言的桥梁。它将看似简单的文本切分任务，发展成了一套复杂的、基于子词的系统工程。通过BPE, WordPiece, Unigram等精巧的算法，现代分词器能够在控制词汇表规模的同时，几乎完全消除未登录词问题，并捕捉到丰富的形态学信息。理解Tokenization的原理、不同算法的特点以及特殊Tokens的作用，对于深入使用和调试基于Transformer的语言模型至关重要。