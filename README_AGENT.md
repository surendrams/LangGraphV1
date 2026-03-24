# LangGraph Python Agent Examples

This directory contains different versions of a LangGraph agent that can execute Python code.

## Files

### 1. `langgraph_python_agent.py` (Original - Requires Server)
- Requires a running LangGraph server at `http://localhost:2024`
- Uses `langgraph_sdk` to connect to the server
- Best for production deployments with LangGraph Studio

**Setup:**
```bash
# Start LangGraph server first
langgraph dev
# Then run the script
python3 langgraph_python_agent.py
```

### 2. `langgraph_python_agent_working.py` (Recommended - Fully Working)
- Standalone version that doesn't require a server
- Uses Claude (Anthropic) as the LLM
- Ready to run with just an API key

**Setup:**
```bash
# Install dependencies
pip install langgraph langchain-core langchain-experimental langchain-anthropic

# Set your API key
export ANTHROPIC_API_KEY='your-key-here'

# Run
python3 langgraph_python_agent_working.py
```

### 3. `langgraph_python_agent_standalone.py` (Template)
- Template version showing the structure
- Requires manual LLM configuration
- Good for learning or customizing with different LLM providers

## Quick Start (Recommended)

1. Install dependencies:
```bash
pip install langgraph langchain-core langchain-experimental langchain-anthropic
```

2. Set your API key:
```bash
export ANTHROPIC_API_KEY='sk-ant-...'
```

3. Run the working version:
```bash
python3 langgraph_python_agent_working.py
```

## What Does It Do?

The agent can:
- Receive natural language queries
- Decide when to use Python to solve problems
- Execute Python code safely
- Return results in natural language

Example queries:
- "Use python to compute the mean of [10, 20, 30]"
- "Calculate the factorial of 5 using Python"
- "Create a list of squares for numbers 1 to 10"

## Using Other LLM Providers

To use OpenAI instead of Anthropic:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4",
    temperature=0
).bind_tools([python_repl_tool])
```

Then set:
```bash
export OPENAI_API_KEY='your-key-here'
```

## Troubleshooting

**Import Error with Tool:**
- Fixed in the updated version - uses `langchain_core.tools` instead of `langchain.tools`

**Connection Error (localhost:2024):**
- Use `langgraph_python_agent_working.py` instead, which doesn't require a server

**No API Key:**
- Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` environment variable

**Module Not Found:**
- Install missing packages: `pip install langgraph langchain-core langchain-experimental langchain-anthropic`
