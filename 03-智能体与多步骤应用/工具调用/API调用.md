# 在 LangChain 中使用工具 (Tool Use)

LangChain为在Agent和Chain中进行工具调用提供了强大的支持。工具是Agent与外部世界交互的桥梁，使其能够获取信息、执行操作或调用其他计算资源。Function Calling是实现工具调用的底层技术，而LangChain则在此基础上提供了更高层次的抽象和更便捷的开发体验。

## 1. LangChain中的工具（Tool）

在LangChain中，一个“工具”本质上是一个具有特定接口的函数或对象，它通常具备以下特征：

-   **名称 (Name)**: 一个独一无二的标识符，告诉LLM这个工具叫什么。
-   **描述 (Description)**: 一段清晰的文字，向LLM解释这个工具的功能、适合在什么场景下使用，以及它的输入输出是什么。这是LLM决定是否使用该工具的关键依据。
-   **参数 (Arguments)**: 定义了工具执行时需要哪些输入。LangChain利用Pydantic模型来定义结构化的参数，这与底层的Function Calling机制完美契合。
-   **执行逻辑 (_run method)**: 工具内部的实际代码，负责执行具体任务。

## 2. 定义工具 (Defining Tools)

LangChain提供了多种定义工具的方式，最常用的是使用`@tool`装饰器和继承`BaseTool`类。

### 2.1. 使用 `@tool` 装饰器

这是最简单、最快捷的方式。你只需要将`@tool`装饰器应用在任何一个Python函数上，LangChain会自动将其转换为一个可用的工具。

-   **函数名** 会被用作工具的`name`。
-   **函数的文档字符串 (docstring)** 会被用作工具的`description`。
-   **函数的类型注解 (type hints)** 会被用来生成参数的JSON Schema。

**示例：**

```python
from langchain_core.tools import tool

@tool
def search(query: str) -> str:
    """Look up things online."""
    # 这是一个伪代码，实际应用中会调用搜索引擎API
    return f"Search results for: {query}"

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return a * b

# 将工具集合成一个列表
tools = [search, multiply]
```

### 2.2. 继承 `BaseTool` 类

当你需要更精细地控制工具的属性，或者函数的参数比较复杂时，可以通过继承`langchain_core.tools.BaseTool`类来创建自定义工具。这种方式更加灵活和强大。

你需要定义：
-   `name`: 工具名称。
-   `description`: 工具描述。
-   `args_schema`: 使用Pydantic模型定义参数的结构和类型。
-   `_run`: 实现工具的核心执行逻辑。

**示例：**

```python
from langchain_core.pydantic_v1 import BaseModel, Field
from langchain_core.tools import BaseTool
from typing import Type

# 1. 定义参数的Pydantic模型
class SearchInput(BaseModel):
    query: str = Field(description="The search query to look up.")

# 2. 创建工具类
class SearchTool(BaseTool):
    name = "search"
    description = "A tool for searching online to find information."
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        """Use the tool."""
        return f"Search results for: '{query}'"

# 实例化工具
tools = [SearchTool()]
```

## 3. 将工具绑定到LLM

定义好工具后，你需要让LLM“知道”这些工具的存在。对于支持Function Calling的模型（如OpenAI, Anthropic, Google等），可以使用`.bind_tools()`方法。

这个方法会将工具的JSON Schema表示附加到对LLM的每次调用中。

```python
from langchain_openai import ChatOpenAI

# 假设已经定义好了 tools = [search, multiply]

# 初始化一个支持Function Calling的LLM
llm = ChatOpenAI(model="gpt-4-turbo")

# 将工具绑定到LLM
llm_with_tools = llm.bind_tools(tools)
```

## 4. 在Agent中使用工具

将LLM与工具绑定后，就可以构建一个Agent来智能地调用它们了。一个典型的Agent流程如下：

1.  **用户输入**: 用户提出一个请求。
2.  **Agent决策**: 带有工具的LLM分析输入，如果认为需要使用工具，则生成一个或多个`tool_calls`。
3.  **工具执行**: `AgentExecutor`或等效的逻辑捕获这些`tool_calls`，解析出工具名和参数，然后执行相应的工具代码。
4.  **结果返回**: 将工具的执行结果返回给LLM。
5.  **生成最终回复**: LLM基于工具返回的信息，生成对用户的最终回答。

**端到端示例：**

```python
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

# 1. 定义工具
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers together."""
    return a * b

tools = [multiply]

# 2. 绑定工具到LLM
llm = ChatOpenAI(model="gpt-4-turbo")
llm_with_tools = llm.bind_tools(tools)

# 3. 创建消息链
query = "What is 3 * 12?"
messages = [HumanMessage(query)]

# 4. 调用LLM
ai_msg = llm_with_tools.invoke(messages)

# 5. 检查并执行工具调用
# ai_msg.tool_calls 会包含LLM希望调用的工具列表
# [{'name': 'multiply', 'args': {'a': 3, 'b': 12}, 'id': 'call_...'}]

# 在实际的Agent中，AgentExecutor会自动处理这一步
# 这里为了演示，我们手动执行
for tool_call in ai_msg.tool_calls:
    selected_tool = {"multiply": multiply}[tool_call["name"].lower()]
    tool_output = selected_tool.invoke(tool_call["args"])
    print(f"Tool output: {tool_output}") # 输出 36
```

在实际开发中，我们通常会使用更高阶的抽象，如`create_openai_tools_agent`和`AgentExecutor`，它们封装了上述第4步和第5步的循环逻辑，使得构建Agent更加简单。

通过这种方式，LangChain将强大的Function Calling能力与灵活的工具定义和Agent执行流程相结合，让开发者可以轻松构建能够执行复杂任务的智能应用。