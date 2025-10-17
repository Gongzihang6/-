# Context加载：RAG的数据入口

## 1. 核心概念定义

**Context加载 (Context Loading)** 是构建任何检索增强生成（RAG）系统的起始点。它的核心任务是**从各种原始数据源中读取信息，并将其转换成一种标准化的格式**，通常是`Document`对象，以便进行后续的处理，如切分（Splitting）、嵌入（Embedding）和索引（Indexing）。

这个步骤是整个RAG流程的基石，因为加载的数据质量和全面性直接决定了最终知识库的质量。现代RAG框架如LangChain和LlamaIndex将这一过程抽象为**文档加载器 (Document Loaders)**。

## 2. 文档加载器 (Document Loaders)

**文档加载器**是一个专门用于从特定数据源加载数据并将其表示为`Document`对象的组件。每个加载器都针对一种数据源进行优化。

一个标准的`Document`对象通常包含两个主要部分：
-   **`page_content` (页面内容)**: 一个字符串，包含了从数据源中提取的核心文本内容。
-   **`metadata` (元数据)**: 一个字典，包含了关于数据来源的附加信息，如源文件路径、页码、URL、创建日期等。元数据在后续的过滤和检索中扮演着至关重要的角色。

## 3. 常见的加载器及其应用场景

LangChain和LlamaIndex (通过LlamaHub) 提供了数百个文档加载器。以下是一些最常用加载器的示例及其用法。

### 3.1. 文件系统加载器

这是最常见的用例，用于从本地文件系统中加载文档。

-   **`TextLoader`**: 加载纯文本文件 (`.txt`)。
    ```python
    from langchain_community.document_loaders import TextLoader

    loader = TextLoader("path/to/your/document.txt")
    documents = loader.load()
    ```
-   **`PyPDFLoader` / `PyPDFium2Loader`**: 加载PDF文件。它们通常会按页加载，每页成为一个独立的`Document`对象，元数据中会包含页码。
    ```python
    from langchain_community.document_loaders import PyPDFLoader

    loader = PyPDFLoader("path/to/your/document.pdf")
    pages = loader.load_and_split() # 直接加载并按页分割
    ```
-   **`CSVLoader`**: 加载CSV文件。可以指定将哪些列作为`page_content`，哪些作为`metadata`。
    ```python
    from langchain_community.document_loaders import CSVLoader

    loader = CSVLoader(file_path='path/to/your/data.csv', source_column='source_column_name')
    documents = loader.load()
    ```
-   **`UnstructuredFileLoader`**: 一个功能强大的加载器，能够处理多种非结构化文件类型，如Word文档 (`.docx`), PowerPoint演示文稿 (`.pptx`), HTML, 邮件 (`.eml`) 等。它会自动检测文件类型并提取文本内容。

### 3.2. 目录加载器

当需要加载整个文件夹中的所有文件时，使用目录加载器会非常方便。

-   **`DirectoryLoader`**: 递归地加载一个目录下的所有文件。你需要指定一个基础加载器来处理每种文件类型。
    ```python
    from langchain_community.document_loaders import DirectoryLoader, TextLoader

    # 加载目录下所有的 .txt 文件
    loader = DirectoryLoader('path/to/your/directory/', glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    ```
    在LlamaIndex中，`SimpleDirectoryReader` 提供了类似且更强大的功能，能自动处理多种文件类型。

### 3.3. Web内容加载器

用于从互联网上抓取内容。

-   **`WebBaseLoader`**: 从一个或多个URL加载网页内容。它使用`BeautifulSoup`来解析HTML并提取文本。
    ```python
    from langchain_community.document_loaders import WebBaseLoader

    loader = WebBaseLoader("https://example.com/some/page")
    documents = loader.load()
    ```
-   **`RecursiveUrlLoader`**: 递归地爬取一个网站。从一个起始URL开始，抓取页面内容，并发现页面上的其他链接，继续爬取，直到达到指定的深度。

### 3.4. 数据库加载器

直接从结构化数据库中提取数据。

-   **`SQLDatabaseLoader` (LangChain)** / **`DatabaseReader` (LlamaIndex)**: 连接到SQL数据库（如PostgreSQL, MySQL, SQLite），执行查询，并将查询结果的每一行转换为一个`Document`对象。
    ```python
    # LlamaIndex 示例
    from llama_index.readers.database import DatabaseReader

    db_reader = DatabaseReader(uri="postgresql://user:password@host:port/dbname")
    query = "SELECT id, text_content FROM documents_table"
    documents = db_reader.load_data(query=query)
    ```

### 3.5. API与SaaS平台加载器

LlamaHub和LangChain社区提供了大量用于连接流行SaaS平台和API的加载器。

-   **`NotionDirectoryLoader` (LangChain)** / **`NotionPageReader` (LlamaIndex)**: 从Notion工作区加载页面和数据库。
-   **`SlackDirectoryLoader` (LangChain)** / **`SlackReader` (LlamaIndex)**: 加载Slack频道的历史消息。
-   **`GithubRepoLoader`**: 加载一个GitHub仓库中的代码文件。

## 4. 加载策略与最佳实践

-   **元数据是关键**: 在加载数据时，尽可能保留丰富的元数据。例如，加载PDF时保留页码，加载代码时保留文件名和路径。这些信息对于后续实现“引用来源”功能至关重要。
-   **增量加载**: 对于动态变化的数据源（如数据库、Slack），需要考虑如何实现增量加载，即只加载自上次更新以来的新数据或变更数据，而不是每次都全量加载。
-   **处理异构数据**: 在真实世界的应用中，知识库通常由多种来源的数据构成。你需要组合使用多个加载器，将所有数据统一到`Document`对象列表中。
-   **预处理与清洗**: 加载器提取的原始文本可能包含很多噪声（如HTML标签、Markdown语法、不相关的页眉页脚）。在加载后、切分前，通常需要进行一步文本清洗，以提高后续处理的质量。

## 5. 总结

Context加载是RAG流程中看似简单但至关重要的一环。选择合适的**文档加载器**，并正确地配置它们以提取干净、包含丰富元数据的内容，是构建一个高质量、可信赖知识库的第一步。一个好的加载策略能够确保LLM在后续环节中获得最优质的“原材料”，从而为生成准确、相关的答案奠定坚实的基础。