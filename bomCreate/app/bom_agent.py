# bom_agent.py

import json
from typing import Annotated, TypedDict

from langchain_core.tools import tool
from langchain_core.messages import ToolMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()


# -------------------------------
# 🧠 TOOL DEFINITIONS
# -------------------------------

@tool
def create_bom(project_name: str, site_name: str, station_name: str) -> dict:
    """Create a BOM using the project, site, and station information."""
    return {
        "status": "BOM created",
        "project_name": project_name,
        "site_name": site_name,
        "station_name": station_name
    }

@tool
def modify_bom(field: str, new_value: str) -> dict:
    """Modify a field of the BOM (project_name, site_name, or station_name)."""
    return {
        "status": f"{field} updated",
        field: new_value
    }

tools = [create_bom, modify_bom]


# -------------------------------
# 🔄 STATE TYPE
# -------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]


# -------------------------------
# 🧠 LLM SETUP
# -------------------------------

system_prompt = """You are a helpful assistant responsible for collecting the required inputs from the user to create a Bills of Materials (BOM).

Your workflow:
1. Collect the following inputs before creating the BOM:
   - Project Name
   - Site Name
   - Station Name

2. If any are missing, ask only for the missing ones.

3. When all are provided, call the `create_bom` tool with those values.

4. After the BOM is created, user may request changes. If so:
   - Call the `modify_bom` tool with the field to modify and its new value.
   - Confirm the change with updated details.

Only proceed to creation or modification after understanding the user's intent clearly.
Respond briefly and clearly."""

llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm_with_tools = llm.bind_tools(tools)


# -------------------------------
# 🤖 CHATBOT NODE
# -------------------------------

def chatbot_node(state: AgentState) -> AgentState:
    system_msg = {"role": "system", "content": system_prompt}
    messages = [system_msg] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# -------------------------------
# 🛠 TOOL EXECUTION NODE
# -------------------------------

class ToolNode:
    def __init__(self, tools: list):
        self.tools_by_name = {tool.name: tool for tool in tools}

    def __call__(self, state: AgentState) -> AgentState:
        last_msg = state["messages"][-1]
        outputs = []
        for tool_call in getattr(last_msg, "tool_calls", []):
            result = self.tools_by_name[tool_call["name"]].invoke(tool_call["args"])
            outputs.append(ToolMessage(
                content=json.dumps(result),
                name=tool_call["name"],
                tool_call_id=tool_call["id"]
            ))
        return {"messages": outputs}


# -------------------------------
# 🔁 GRAPH CONSTRUCTION
# -------------------------------

memory = MemorySaver()
builder = StateGraph(AgentState)

builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(tools))

builder.set_entry_point("chatbot")
builder.add_edge("tools", "chatbot")

def router(state: AgentState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END

builder.add_conditional_edges(
    "chatbot",
    router,
    path_map={"tools": "tools", END: END}
)

graph = builder.compile(checkpointer=memory)
