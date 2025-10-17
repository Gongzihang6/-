# LangChain Agents

LangChain Agents是LangChain框架中最强大、最复杂的组件之一。它使得语言模型不再仅仅是一个被动的文本生成器，而是一个能够主动思考、决策和行动的**智能代理**。Agent的核心思想是：**使用一个语言模型（LLM）来选择并调用一系列工具（Tools），直到完成用户指定的任务。**

## 1. 核心概念

一个LangChain Agent由以下几个关键部分组成：

1.  **Agent (智能体)**: 这不是一个具体的类，而是一个概念，指代那个负责决策的LLM。它接收用户的输入和之前步骤的执行历史，然后输出下一步的行动或最终答案。

2.  **Tools (工具)**: 工具是Agent可以使用的功能模块。一个工具可以是一个简单的函数、一个外部API、一个搜索引擎，甚至可以是另一个Chain。Agent通过调用工具来与外部世界交互、获取信息或执行任务。
    -   例如：`DuckDuckGoSearchRun` (网页搜索), `PythonREPLTool` (执行Python代码), `requests` (调用API)。

3.  **LLM (语言模型)**: 这是Agent的“大脑”。它负责理解用户意图，进行推理和规划，并决定调用哪个工具。

4.  **AgentExecutor (智能体执行器)**: 这是Agent的“运行时”。它负责驱动整个Agent的执行循环。`AgentExecutor`接收用户输入，将其传递给Agent（LLM）进行思考，然后解析Agent的输出。如果Agent决定调用一个工具，`AgentExecutor`就执行该工具，并将结果（Observation）返回给Agent，让其进行下一步思考。这个过程会一直循环，直到Agent认为任务已经完成并给出最终答案。

## 2. Agent的工作流程：以ReAct为例

**ReAct (Reason + Act)** 是驱动大多数LangChain Agent的经典框架。它将“思考”和“行动”明确地分离开来，使得Agent的决策过程非常透明。其工作流程如下：

1.  **User Input**: 用户提供一个初始任务或问题。例如：“谷歌的创始人拉里·佩奇现在多大年纪？这个年纪的五次方是多少？”

2.  **Thought (思考)**: `AgentExecutor`将任务和可用的工具列表格式化后，发送给LLM。LLM进行第一次“思考”。
    > **Thought**: 我需要先找到拉里·佩奇的年龄，然后再计算这个年龄的五次方。第一步是搜索他的年龄。我可以使用搜索工具。

3.  **Action (行动)**: 基于这个思考，LLM会输出一个结构化的指令，告诉`AgentExecutor`要调用哪个工具以及输入参数是什么。
    > **Action**: `Tool: search`, `Tool Input: "Larry Page age"`

4.  **Observation (观察)**: `AgentExecutor`解析这个`Action`，执行`search`工具，并得到一个返回结果（`Observation`）。
    > **Observation**: “拉里·佩奇出生于1973年3月26日，截至2024年，他51岁。”

5.  **Thought (新一轮思考)**: `AgentExecutor`将这个`Observation`连同之前的历史一起再次发送给LLM。LLM基于新信息进行下一步思考。
    > **Thought**: 我已经知道拉里·佩奇的年龄是51岁。现在我需要计算51的五次方。我可以使用计算器或Python REPL工具来完成这个计算。

6.  **Action (新一轮行动)**: LLM输出新的行动指令。
    > **Action**: `Tool: python_repl`, `Tool Input: "print(51**5)"`

7.  **Observation (新一轮观察)**: `AgentExecutor`执行Python代码，得到计算结果。
    > **Observation**: `345025251`

8.  **Thought (最终思考)**: LLM再次接收到观察结果，并判断任务是否已经完成。
    > **Thought**: 我已经找到了拉里·佩奇的年龄是51岁，并且计算出了51的五次方是345025251。我已经完成了用户的所有要求，可以给出最终答案了。

9.  **Final Answer (最终答案)**: LLM输出最终答案，`AgentExecutor`检测到这是最终答案，于是停止循环，并将结果返回给用户。
    > **Final Answer**: 拉里·佩奇现在51岁，这个年纪的五次方是345,025,251。

## 3. 如何构建一个Agent

在LangChain中，构建一个Agent通常涉及以下步骤：

**代码示例：**

```python
import os
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.tools import DuckDuckGoSearchRun, PythonREPLTool
from langchain import hub

# 1. 设置环境 (确保你的OPENAI_API_KEY已设置)
# os.environ["OPENAI_API_KEY"] = "your_key_here"

# 2. 初始化LLM
llm = ChatOpenAI(temperature=0)

# 3. 定义工具 (Tools)
# LangChain提供了一系列预置的工具
tools = [
    DuckDuckGoSearchRun(),
    PythonREPLTool()
]

# 4. 创建Agent
# LangChain提供了一个hub，可以方便地拉取预置的Agent Prompt模板
# "hwchase17/react" 是一个实现了ReAct逻辑的经典Prompt
prompt = hub.pull("hwchase17/react")

# create_react_agent是一个高级函数，它将LLM、工具和Prompt组合在一起，
# 创建一个遵循ReAct逻辑的Agent（实际上是一个Runnable对象）
agent = create_react_agent(llm, tools, prompt)

# 5. 创建并运行AgentExecutor
# AgentExecutor负责实际的执行循环
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# 6. 运行Agent
query = "What is the 5th power of Larry Page's age?"
response = agent_executor.invoke({"input": query})

print(response["output"])
```

这个例子清晰地展示了如何将LLM、工具和Agent逻辑（通过`create_react_agent`和`prompt`）结合起来，并通过`AgentExecutor`来驱动一个能够解决多步问题的智能代理。