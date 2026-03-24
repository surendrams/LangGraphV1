# langgraph_python_agent_working.py
# A fully working LangGraph agent that can execute Python code
# Requires: pip install langgraph langchain-core langchain-experimental langchain-anthropic

from typing import Annotated, Any, Sequence, TypedDict, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, AnyMessage
from langchain_core.tools import tool
from langchain_experimental.utilities import PythonREPL
import os


# Set up the Python REPL tool
python_repl = PythonREPL()

@tool
def python_repl_tool(code: str) -> str:
    """Execute Python code and return output. Use this to perform calculations and data processing."""
    try:
        result = python_repl.run(code)
        return f"Output:\n{result}"
    except Exception as e:
        return f"Error: {str(e)}"


# Define the state
class AgentState(TypedDict):
    messages: Annotated[Sequence[AnyMessage], add_messages]


def should_continue(state: AgentState) -> Literal["continue", "end"]:
    """Determine if we should continue or end."""
    messages = state["messages"]
    last_message = messages[-1]

    # If there are tool calls, continue to execute them
    if isinstance(last_message, AIMessage):
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "continue"
    
    return "end"


def call_model(state: AgentState):
    """Call the LLM with the current state."""
    try:
        from langchain_anthropic import ChatAnthropic

        # Initialize the model with tool binding
        model = ChatAnthropic(
            model_name="claude-sonnet-4-20250514",
            timeout=10,
            stop=None
        ).bind_tools([python_repl_tool])

        messages = state["messages"]
        response = model.invoke(messages)

        return {"messages": [response]}

    except ImportError:
        return {
            "messages": [
                AIMessage(content="Error: langchain-anthropic not installed. Run: pip install langchain-anthropic")
            ]
        }
    except Exception as e:
        return {
            "messages": [
                AIMessage(content=f"Error calling model: {str(e)}\nMake sure ANTHROPIC_API_KEY is set.")
            ]
        }


def call_tools(state: AgentState):
    """Execute the tools that were called."""
    messages = state["messages"]
    last_message = messages[-1]

    if isinstance(last_message, AIMessage):
        tool_calls = last_message.tool_calls
        tool_messages = []

    for tool_call in tool_calls:
        print(f"🔧 Executing: {tool_call['name']}")
        print(f"   Args: {tool_call['args']}")

        if tool_call["name"] == "python_repl_tool":
            result = python_repl_tool.invoke(tool_call["args"])
            print(f"   Result: {result[:100]}...")

            tool_messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=tool_call["id"]
                )
            )

    return {"messages": tool_messages}


def workflow_agent() -> Any:
    """Build and compile the agent graph."""
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tools)

    # Set entry point
    workflow.set_entry_point("agent")

    # Add conditional edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "tools",
            "end": END
        }
    )

    # Add edge from tools back to agent
    workflow.add_edge("tools", "agent")

    return workflow.compile()


def run_agent(query: str):
    """Run the agent with a given query."""
    print("=" * 70)
    print("🤖 LangGraph Python Agent")
    print("=" * 70)

    # Check for API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\n❌ Error: ANTHROPIC_API_KEY not found!")
        print("\nSet it with:")
        print("  export ANTHROPIC_API_KEY='your-key-here'")
        print("\nOr create a .env file with:")
        print("  ANTHROPIC_API_KEY=your-key-here")
        return

    print(f"\n💬 Query: {query}\n")

    # Create the agent
    app = workflow_agent()

    # Initial state
    initial_state = {
        "messages": [HumanMessage(content=query)]
    }

    # Run the agent
    try:
        final_state = app.invoke(initial_state)

        # Print the final response
        print("\n" + "=" * 70)
        print("✅ Final Response:")
        print("=" * 70)

        last_message = final_state["messages"][-1]
        if isinstance(last_message, AIMessage):
            print(last_message.content)
        else:
            print(last_message)

    except Exception as e:
        print(f"\n❌ Error running agent: {str(e)}")


def main():
    # Example queries
    queries = [
        "Use python to compute the mean of [10, 20, 30] and show me the code you used.",
        # "Calculate the factorial of 5 using Python.",
        # "Create a list of squares for numbers 1 to 10.",
    ]

    for query in queries:
        run_agent(query)
        print("\n")


if __name__ == "__main__":
    main()
