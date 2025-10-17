# LangGraph: 构建有状态、循环的Agent

虽然LangChain的`AgentExecutor`是运行Agent的便捷方式，但它像一个“黑盒子”，对内部的循环逻辑控制有限。当我们想构建更复杂、更可控的Agent时，例如需要“人机协同”（Human-in-the-loop）或修改内部工作流，`AgentExecutor`就显得力不从心。

为了解决这个问题，LangChain团队推出了**LangGraph**。LangGraph是一个基于LangChain表达式语言（LCEL）构建的库，专门用于创建有状态的、可循环的多步应用。它将Agent的工作流程明确地建模为一个**图（Graph）**，让开发者可以完全控制Agent的每一个步骤。

## 1. 核心概念

LangGraph的核心思想是将Agent的逻辑流程图化。一个图由以下几个部分组成：

1.  **State (状态)**: 这是一个在图的整个生命周期中传递和更新的对象。它通常是一个字典或Pydantic模型，包含了所有需要追踪的信息，如输入问题、聊天历史、中间步骤的思考和观察结果等。图中的每个节点都可以读取和修改这个状态对象。

2.  **Nodes (节点)**: 节点是图中的基本计算单元。每个节点都是一个函数或LCEL `Runnable`。它接收当前的状态作为输入，执行某些操作（如调用LLM、执行工具），然后返回一个包含状态更新的字典。LangGraph会自动将返回的更新合并到主状态中。

3.  **Edges (边)**: 边定义了节点之间的连接，即控制流。LangGraph中有两种关键的边：
    *   **常规边 (Standard Edge)**: 连接一个节点到另一个节点。例如，在`A`节点执行完毕后，流程总是进入`B`节点。
    *   **条件边 (Conditional Edge)**: 这是实现复杂逻辑的关键。一个条件边可以根据当前的状态，动态地决定流程应该走向哪个节点。例如，在LLM思考之后，根据其输出是“需要调用工具”还是“给出最终答案”，来决定是走向“工具执行”节点还是“结束”节点。

4.  **Graph (图)**: `StatefulGraph`是所有组件的容器。你需要在图中注册所有的节点和边，并指定一个入口点（Entry Point）和一个（可选的）出口点（Finish Point）。

## 2. 用LangGraph重构Agent

让我们看看如何用LangGraph从零开始构建一个与上一节中`AgentExecutor`功能相同的Agent。

**代码示例：**

```python
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor

# 1. 定义工具 (Tools)
tools = [DuckDuckGoSearchRun()]
tool_executor = ToolExecutor(tools)

# 2. 定义模型并绑定工具
# 我们让模型总是以Tool Calling的方式输出
model = ChatOpenAI(temperature=0, streaming=True).bind_tools(tools)

# 3. 定义状态 (State)
# 状态对象将包含所有在Agent执行过程中需要追踪的信息
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# 4. 定义节点 (Nodes)
# 节点是图中的计算单元，接收状态，返回对状态的更新

# 节点1: 调用LLM进行思考
def should_continue(state: AgentState) -> str:
    """条件边函数：决定是继续调用工具还是结束"""
    last_message = state['messages'][-1]
    # 如果没有工具调用，说明任务完成
    if not last_message.tool_calls:
        return "end"
    # 否则，继续执行工具
    return "continue"

# 节点2: 调用模型（Agent的大脑）
def call_model(state: AgentState):
    """调用LLM进行决策"""
    messages = state['messages']
    response = model.invoke(messages)
    # 返回一个包含新消息的字典，LangGraph会自动更新状态
    return {"messages": [response]}

# 节点3: 执行工具
def call_tool(state: AgentState):
    """执行工具并将结果返回"""
    last_message = state['messages'][-1]
    action = last_message.tool_calls[0]
    # 调用ToolExecutor执行工具
    tool_output = tool_executor.invoke(action)
    # 将工具执行结果包装成ToolMessage
    tool_message = ToolMessage(content=str(tool_output), tool_call_id=action['id'])
    return {"messages": [tool_message]}

# 5. 构建图 (Graph)
# 初始化一个状态图
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("agent", call_model)
workflow.add_node("action", call_tool)

# 设置入口点
workflow.set_entry_point("agent")

# 添加条件边
workflow.add_conditional_edges(
    "agent", # 从agent节点出发
    should_continue, # 调用should_continue函数判断
    {
        "continue": "action", # 如果返回"continue"，则流向action节点
        "end": END # 如果返回"end"，则结束流程
    }
)

# 添加常规边
workflow.add_edge('action', 'agent') # action节点执行完后，总是返回agent节点进行下一轮思考

# 6. 编译并运行图
app = workflow.compile()

# 运行
from langchain_core.messages import HumanMessage

inputs = {"messages": [HumanMessage(content="what is the weather in sf")]}
for output in app.stream(inputs):
    # stream()返回每个计算节点的输出
    for key, value in output.items():
        print(f"Output from node '{key}':")
        print("---")
        print(value)
    print("\n---\n")

```

## 3. LangGraph的优势

-   **显式与可控**: Agent的每一步逻辑都由你定义的节点和边明确表示，没有“黑盒子”。这使得调试、修改和扩展Agent变得非常容易。
-   **有状态与循环**: LangGraph天生就是为处理循环和状态而设计的，完美契合Agent的“思考-行动”循环模式。
-   **灵活性**: 节点可以是任何Python函数，这意味着你可以轻松地在Agent流程中加入任何自定义逻辑，例如调用数据库、与外部服务交互、或者加入“人机协同”的暂停步骤。
-   **流式处理**: LangGraph支持对中间步骤的流式输出，你可以实时观察到Agent的每一步思考和行动，极大地提升了用户体验。
-   **并发与并行**: 对于更复杂的图，LangGraph支持并行执行多个节点，从而提高效率。