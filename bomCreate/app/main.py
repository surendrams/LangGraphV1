from fastapi import FastAPI, Request
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage
from typing import cast
from app.bom_agent import AgentState

from app.bom_agent import graph

import json

app = FastAPI()

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    user_input = body.get("input")
    thread_id = body.get("thread_id", "default")

    if not user_input:
        return {"error": "Missing input message"}

    async def event_generator():
        try:
            for step in graph.stream(
                input = cast(AgentState, 
                             { "messages": [HumanMessage(content=user_input)]}),
                             config={"configurable": {"thread_id": thread_id}}, 
                             stream_mode="values"):
                for value in step.values():
                    if isinstance(value, dict) and "messages" in value:
                        for msg in value["messages"]:
                            yield {
                                # "event": "message",
                                "data": json.dumps({"type": msg.type, "text": msg.content})
                            }
                    elif isinstance(value, list):
                        for msg in value:
                            yield {
                                # "event": "message",
                                "data": json.dumps({"type": msg.type, "text": msg.content})
                            }
                    else:
                        yield {
                            # "event": "message",
                            "data": json.dumps({"type": "text", "text": str(value)})
                        }
        except Exception as e:
            yield {
                "event": "error",
                "data": str(e)
            }

    return EventSourceResponse(event_generator())
