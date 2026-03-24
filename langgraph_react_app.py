from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from langgraph.graph import StateGraph
from langchain_core.runnables import Runnable
from langchain.agents import Tool, create_react_agent, AgentExecutor
from langchain_core.tools import BaseTool
from langchain_core.tools import render_text_description

from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from typing import TypedDict, List, Optional, AsyncIterator, Dict, Any
import asyncio
import uuid
from dotenv import load_dotenv
import logging

load_dotenv()

# ---------- Logging Setup ----------
logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

# ---------- State Definition ----------
class GraphState(TypedDict):
    session_id: str
    question: str
    intermediate_steps: List[str]
    final_answer: Optional[str]

# ---------- Tools ----------
def math_tool(input: str) -> str:
    try:
        return str(eval(input))
    except Exception as e:
        return f"Math error: {str(e)}"

def search_tool(input: str) -> str:
    return f"Search results for '{input}'"

tools: List[BaseTool] = [
    Tool(
        name="Calculator",
        func=math_tool,
        description="Useful for math calculations. Input should be an arithmetic expression."
    ),
    Tool(
        name="Search",
        func=search_tool,
        description="Useful for general knowledge or factual lookups."
    )
]

# ---------- LangChain Agent Setup ----------
llm = ChatOpenAI(model="gpt-4o", temperature=0)

prompt = PromptTemplate.from_template(
"""
You are a helpful AI agent that can use tools to answer questions.

You should use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Available tools:
{tools}

Begin!

Question: {input}
{agent_scratchpad}
"""
)


agent_runnable = create_react_agent(llm=llm, tools=tools, prompt=prompt)
agent = AgentExecutor(agent=agent_runnable, tools=tools, verbose=True, handle_parsing_errors=True)

# ---------- In-Memory Session Storage ----------
session_memory: Dict[str, List[str]] = {}

# ---------- LangGraph Node ----------

async def react_node(state: GraphState) -> GraphState:
    session_id = state["session_id"]
    question = state["question"]
    memory = session_memory.setdefault(session_id, [])
    reasoning_log = []

    logger.info(f"Session {session_id} - Processing question: {question}")

    # Prepare the full input dictionary for the custom prompt
    tool_descriptions = render_text_description(tools)
    prompt_input = {
        "input": question,
        "tools": tool_descriptions,
        "tool_names": ", ".join([tool.name for tool in tools]),
        "agent_scratchpad": "\n".join(memory),  # or "" for fresh
    }

    # Stream reasoning
    async for step in agent.astream_log(prompt_input):
        reasoning_log.append(str(step))
        await asyncio.sleep(0.05)

    memory.extend(reasoning_log)
    final_answer = reasoning_log[-1] if reasoning_log else "No answer."

    return {
        **state,
        "intermediate_steps": reasoning_log,
        "final_answer": final_answer,
    }

# ---------- LangGraph Setup ----------
graph = StateGraph(GraphState)
graph.add_node("react_agent", react_node)
graph.set_entry_point("react_agent")
graph.set_finish_point("react_agent")
runnable = graph.compile()

# ---------- FastAPI App Setup ----------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/start")
def start_session():
    session_id = str(uuid.uuid4())
    session_memory[session_id] = []
    logger.info(f"Started new session: {session_id}")
    return {"session_id": session_id}

@app.post("/ask")
async def ask_question(request: Request):
    body = await request.json()
    question = body.get("question")
    session_id = body.get("session_id")

    if not question or not session_id:
        return {"error": "Missing question or session_id"}

    state: GraphState = {
        "session_id": session_id,
        "question": question,
        "intermediate_steps": [],
        "final_answer": None
    }

    async def event_stream() -> AsyncIterator[str]:
        async for chunk in runnable.astream(state):
            if chunk.get("intermediate_steps"):
                for step in chunk["intermediate_steps"]:
                    yield f"data: {step}\n\n"
            if chunk.get("final_answer"):
                yield f"data: {chunk['final_answer']}\n\n"
                yield "event: done\ndata: END\n\n"
                break


    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.get("/memory/{session_id}")
def get_memory(session_id: str):
    return {"history": session_memory.get(session_id, [])}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

#curl -X POST http://localhost:8000/start
#curl -N -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"session_id": "c259596d-5775-4073-a39a-0a5d9bb4d5cc", "question": "What is 12 * 8?" }'
#curl -X GET http://localhost:8000/memory/c259596d-5775-4073-a39a-0a5d9bb4d5cc

