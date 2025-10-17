# LlamaIndex中的Agent

LlamaIndex以其强大的数据索引和检索（RAG）能力而闻名，但它同样提供了一套强大且易于使用的Agent框架。LlamaIndex中的Agent是一个由LLM驱动的知识工作者，能够智能、自主地利用**工具（Tools）**来完成单一或多步的复杂任务。

与LangChain的Agent相比，LlamaIndex的Agent在设计上更倾向于与**数据**进行深度交互，其许多高级功能都围绕着如何智能地查询和处理一个或多个数据索引来构建。

## 1. 核心组件

LlamaIndex Agent的构成与LangChain非常相似，主要包括：

1.  **LLM**: Agent的“大脑”，负责推理、规划和决策。LlamaIndex支持OpenAI、HuggingFace、Anthropic等多种LLM。
2.  **Tools (工具)**: Agent可以执行的函数。LlamaIndex通过`FunctionTool`可以极 kỳ 方便地将任何Python函数（无论简单还是复杂）包装成Agent可以调用的工具。
3.  **Agent Runner (Agent执行器)**: 这是驱动Agent运行的引擎。它负责协调LLM的思考和工具的执行。最核心的执行器是`ReActAgent`。

## 2. LlamaIndex中的Agent类型

LlamaIndex提供了几种不同类型的Agent，以适应不同的LLM能力和使用场景。

### 2.1. `ReActAgent`

这是最基础也是最通用的Agent，它严格遵循**ReAct (Reason + Act)** 的工作流程。LLM通过生成文本中的特定标记（如`Thought: ...`, `Action: ...`, `Observation: ...`）来进行思考和决策。`ReActAgent`会解析这些文本，执行相应的工具，并将结果反馈给LLM。它适用于任何能够进行良好文本补全的LLM。

**代码示例：**

```python
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from llama_index.core.agent import ReActAgent

# 1. 定义工具函数
def multiply(a: int, b: int) -> int:
    """Multiply two integers and returns the result integer"""
    return a * b

def add(a: int, b: int) -> int:
    """Add two integers and returns the result integer"""
    return a + b

# 2. 将函数包装成FunctionTool
multiply_tool = FunctionTool.from_defaults(fn=multiply)
add_tool = FunctionTool.from_defaults(fn=add)

# 3. 初始化LLM和Agent
llm = OpenAI(model="gpt-3.5-turbo")
agent = ReActAgent.from_tools([multiply_tool, add_tool], llm=llm, verbose=True)

# 4. 运行Agent
response = agent.chat("What is (121 * 3) + 42?")
print(str(response))
# Agent会首先思考需要先做乘法再做加法，然后依次调用multiply_tool和add_tool，最后得出答案405。
```

### 2.2. `OpenAIAgent`

这类Agent专为支持**原生工具调用（Function Calling）**的OpenAI模型（如`gpt-3.5-turbo-0613`及更高版本）设计。它不再依赖于解析LLM生成的文本，而是直接利用模型输出的结构化工具调用指令。这使得Agent的运行更可靠、更高效，并且能更好地处理复杂的工具参数。

**代码示例：**

```python
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from llama_index.core.agent import OpenAIAgent

# (工具定义与上面相同)

# 3. 初始化LLM和Agent
# 注意：需要使用支持工具调用的模型
llm = OpenAI(model="gpt-4-turbo")
agent = OpenAIAgent.from_tools([multiply_tool, add_tool], llm=llm, verbose=True)

# 4. 运行Agent
response = agent.chat("What is (121 * 3) + 42?")
print(str(response))
```

### 2.3. 高级Agent：数据Agent

LlamaIndex的真正威力体现在其**数据Agent**上。这类Agent被设计用来与一个或多个**查询引擎（Query Engine）**或**图索引（Graph Index）**进行交互。这里的“工具”不再是简单的函数，而是一个完整的RAG查询管道。

例如，你可以创建一个`QueryEngineTool`，它封装了一个能够查询PDF文档的查询引擎。然后，Agent就可以通过调用这个工具来回答关于该PDF的问题。

更进一步，**`QueryPlanTool`**允许Agent为复杂问题制定一个多步骤的查询计划。例如，对于问题“请对比公司A和公司B的年度财报”，Agent可以制定如下计划：
1.  使用“公司A财报查询工具”查询其关键指标。
2.  使用“公司B财报查询工具”查询其关键指标。
3.  综合步骤1和2的结果，进行对比分析并生成答案。

这种与数据索引的深度集成为LlamaIndex Agent赋予了强大的知识获取和分析能力。

## 3. LlamaIndex vs. LangChain Agents

| 特性 | LangChain Agents | LlamaIndex Agents |
| :--- | :--- | :--- |
| **核心焦点** | 通用性、灵活性、框架的模块化 | 数据、索引、RAG的深度集成 |
| **构建方式** | 提供`AgentExecutor`作为高级抽象，也提供`LangGraph`等工具进行底层、精细化的控制 | 提供`ReActAgent`, `OpenAIAgent`等高级、易于使用的Agent抽象 |
| **数据交互** | 通过创建自定义工具（如`VectorStoreToolkit`）来与数据交互 | 将与数据索引的交互作为核心特性，提供了`QueryEngineTool`等原生高级工具 |
| **生态系统** | 更庞大、更通用的工具和集成生态 | 专注于数据处理和RAG的工具和集成 |
| **易用性** | `AgentExecutor`易于上手，但自定义Agent需要更陡峭的学习曲线（如LangGraph） | 高级Agent抽象（如`ReActAgent`）非常易于使用，开箱即用体验良好 |

**总结**：
-   如果你需要构建一个高度定制化、逻辑复杂的通用Agent，或者需要对Agent的内部循环进行精细控制，**LangChain**（尤其是`LangGraph`）可能是更好的选择。
-   如果你的核心任务是围绕一个或多个文档、数据库等数据源构建一个智能问答或分析Agent，**LlamaIndex**的Agent框架提供了更直接、更强大的支持。