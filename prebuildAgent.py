from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from typing import Sequence

from langgraph.prebuilt import create_react_agent
from langgraph.prebuilt.chat_agent_executor import AgentState

from dotenv import load_dotenv

load_dotenv()

# Tool function
def get_weather(city: str) -> str:
    return f"Weather in {city}"

# Model setup
model = init_chat_model(model="anthropic:claude-opus-4-20250514", temperature=0)

# Prompt function (dynamic)
def prompt(state: AgentState, config: RunnableConfig) -> Sequence[BaseMessage]:
    user_name = config.get("user_name")
    if user_name:
        system_msg = f"You are a helpful assistant. Address the user as {user_name}."
        system_message = SystemMessage(content=system_msg)
        return [system_message] + list(state["messages"])
    else:
        return list(state["messages"])

# Agent creation (no cast needed)
agent = create_react_agent(
    model=model,
    tools=[get_weather],
    prompt=prompt,  # ✅ just pass the function
)

# Run the agent
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What is the weather in Bangalore"}]},
    config={
        "configurable": {
            "user_name": "Alex"
        }
    }
)

for msg in result["messages"]:
    if isinstance(msg, HumanMessage):
        print("🧑 Human:", msg.content)
    elif isinstance(msg, AIMessage):
        if isinstance(msg.content, list):
            # Claude sometimes returns list of tool_use + text
            for part in msg.content:
                if isinstance(part, dict) and part.get("type") == "text":
                    print("🤖 AI:", part["text"])
        else:
            print("🤖 AI:", msg.content)