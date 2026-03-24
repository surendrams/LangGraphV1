from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
from typing import Annotated, Iterator
from mytypes import ChatState
from graph import build_graph
from db import save_chat
from langchain_core.messages import HumanMessage, BaseMessage

app = FastAPI()
graph = build_graph()

@app.post("/chat/")
def chat(
    user_name: Annotated[str, Query(min_length=1)],
    initial_msg: Annotated[BaseMessage, Query(max_length=200)]
):
    state: ChatState = {
        "user_name": user_name,
        "messages": [initial_msg]
    }

    def stream() -> Iterator[str]:
        for step in graph.stream(state):
            if step.get("messages"):
                yield f"data: {step['messages'][-1]}\n\n"
        save_chat(user_name, step)

    return StreamingResponse(stream(), media_type="text/event-stream")
