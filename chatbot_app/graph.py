from langgraph.graph import StateGraph, END
from langchain.agents import create_react_agent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.tools.render import render_text_description
from dotenv import load_dotenv

from mytypes import ChatState
from tools import get_user_info

load_dotenv()

# 🛠️ Setup tools
tools = [get_user_info]
tool_descriptions = render_text_description(tools)
tool_names = ", ".join([t.name for t in tools])

# 🧠 Custom ReAct Prompt Template with placeholders
template = '''Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer  
Thought: you should always think about what to do  
Action: the action to take, should be one of [{tool_names}]  
Action Input: the input to the action  
Observation: the result of the action  
... (this Thought/Action/Action Input/Observation can repeat N times)  
Thought: I now know the final answer  
Final Answer: the final answer to the original input question

Begin!

Question: {input}  
{agent_scratchpad}'''

# ⚠️ These variables must match the placeholders above
prompt = PromptTemplate(
    input_variables=["input", "agent_scratchpad", "tools", "tool_names"],
    template=template
)

# 🧠 LLM
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

# 🔁 Memory for multi-turn conversation
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, input_key="input")

# 🤖 Agent with custom prompt
agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

# 🔄 AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    memory=memory,
    handle_parsing_errors=True
)

# 🔁 LangGraph Step Function
def react_step(state: ChatState, config: RunnableConfig = {}) -> ChatState:
    user_input = state["messages"][-1]
    # ✅ If it's a HumanMessage, extract content
    if isinstance(user_input, HumanMessage):
        input_text = user_input.content
    elif isinstance(user_input, str):  # fallback
        input_text = user_input
    else:
        raise ValueError(f"Unexpected message type: {type(user_input)}")
    result = agent_executor.invoke({
        "input": user_input,
        "tools": tool_descriptions,
        "tool_names": tool_names
    })
    return {
        **state,
        "messages": state["messages"] + [result["output"]],
        "last_action": "end"
    }

# 🧱 LangGraph Flow Builder
def build_graph():
    builder = StateGraph(ChatState)
    builder.add_node("react_step", react_step)
    builder.set_entry_point("react_step")
    builder.add_edge("react_step", END)
    return builder.compile()
