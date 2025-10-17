# Function Calling 原理

## 1. 核心概念

**Function Calling**（函数调用）是现代大型语言模型（LLM）提供的一项革命性功能，它允许开发者在与LLM交互时，向其**描述**一系列可用的函数或工具，然后让LLM在需要时，**智能地选择**一个或多个函数，并以**结构化的JSON格式**生成调用该函数所需的参数。

本质上，它不是LLM自己去“执行”代码，而是LLM根据对话的上下文，判断出应该使用哪个外部工具来最高效地完成用户的请求，并为你准备好调用这个工具所需的一切——函数名和参数。

这解决了传统基于纯文本提示（Prompt Engineering）来驱动工具使用的核心痛点：
-   **传统方法的痛点**: 
    -   **输出不稳定**: 依赖LLM生成特定格式的文本（如`Tool: search['query']`），这种格式容易因模型版本、随机性等因素变化，难以稳定解析。
    -   **参数提取困难**: 如果函数有多个复杂参数，让LLM以纯文本形式可靠地输出所有参数非常困难，经常出现遗漏、格式错误等问题。
    -   **易受攻击**: 提示词容易被用户输入干扰（Prompt Injection），导致LLM生成错误的工具调用指令。

-   **Function Calling的优势**:
    -   **结构化输出**: LLM被专门训练过，当它决定使用某个函数时，会强制以严格的JSON格式输出函数名和参数。这个JSON可以直接被代码解析和使用，极大地提高了可靠性。
    -   **降低幻觉**: 模型被引导去使用它“知道”的函数，而不是在不确定时编造答案。
    -   **安全性**: 将“决定调用”和“实际执行”解耦。LLM只负责生成调用请求，而执行权完全掌握在开发者手中。开发者可以在执行前进行验证、权限检查等操作。

## 2. 工作流程

一个完整的Function Calling流程是一个闭环，通常包含以下步骤：

**Step 1: 定义函数 (Define)**

开发者首先需要以一种特定的格式（通常是JSON Schema）来向LLM描述你的工具。这个描述就是“函数签名”，它告诉LLM这个函数叫什么、有什么功能、需要哪些参数、每个参数的类型和描述是什么。

*示例：定义一个查询天气的函数* 
```json
{
  "name": "get_current_weather",
  "description": "Get the current weather in a given location",
  "parameters": {
    "type": "object",
    "properties": {
      "location": {
        "type": "string",
        "description": "The city and state, e.g. San Francisco, CA"
      },
      "unit": {
        "type": "string",
        "enum": ["celsius", "fahrenheit"]
      }
    },
    "required": ["location"]
  }
}
```

**Step 2: 发送请求 (Request)**

将用户的查询连同你定义的所有函数签名，一起发送给LLM。在API调用中，这通常是一个名为`tools`或`functions`的参数。

*示例：用户提问* 
> "What's the weather like in Boston?"

**Step 3: LLM决策与生成调用 (Generate Call)**

LLM分析用户的意图。它发现“查天气”这个需求正好匹配了它所知道的`get_current_weather`函数。于是，它不会直接回答问题，而是会返回一个特殊的响应，其中包含一个`tool_calls`或`function_call`字段。

*示例：LLM的返回* 
```json
{
  "tool_calls": [
    {
      "id": "call_abc123",
      "type": "function",
      "function": {
        "name": "get_current_weather",
        "arguments": "{\"location\": \"Boston, MA\"}"
      }
    }
  ]
}
```
注意，`arguments`字段是一个**字符串形式的JSON**，需要再次解析。

**Step 4: 执行函数 (Execute)**

你的代码接收到LLM的响应后：
1.  检查`tool_calls`字段是否存在。
2.  解析出函数名`get_current_weather`和参数`{"location": "Boston, MA"}`。
3.  在你的后端代码中，真正地调用你本地的`get_current_weather("Boston, MA")`函数。
4.  假设这个函数执行后返回了结果：`{"temperature": "22", "unit": "celsius", "description": "Sunny"}`。

**Step 5: 返回结果给LLM (Respond)**

最后，你需要将函数的执行结果再次发送给LLM，形成一个完整的闭环。这次发送时，你需要附加上一步中LLM返回的`tool_call_id`（`call_abc123`），这样LLM就知道这个结果是对应哪一次的工具调用。

*示例：将工具执行结果发回给LLM*

**Step 6: LLM总结答案 (Summarize)**

LLM接收到函数执行的结果后，它现在同时拥有了用户的原始问题和完成问题所需的数据。它会将这些信息整合成一个自然的、人类可读的语言回答用户。

*示例：LLM的最终回答*
> "The current weather in Boston is 22°C and sunny."

![Function Calling Flow](https://miro.medium.com/v2/resize:fit:1400/format:webp/1*Js-Cg_3j33tT2a_1a2vW-Q.png)
*(图片来源: Baseten Blog)*

## 3. 核心优势总结

-   **可靠性**: 强制的结构化JSON输出，从根本上解决了从自然语言中解析意图和参数的不可靠问题。
-   **多工具调用**: 先进的模型（如GPT-4, Claude 3）支持在一次对话中并行调用多个函数，例如“帮我查一下北京和上海的天气”，LLM可以一次性生成两个`get_current_weather`的调用请求。
-   **安全性与控制**: 执行权始终在开发者手中。你可以审查LLM的调用意图，拒绝不合理的请求，或者在执行前后增加额外的逻辑。
-   **简化提示**: 你不再需要绞尽脑汁地在Prompt中设计复杂的指令来引导模型输出特定格式。你只需要清晰地描述你的工具，剩下的交给模型。

Function Calling是构建可靠、可扩展、生产级别的LLM应用（尤其是Agent）的基石技术。