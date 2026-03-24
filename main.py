# =============================
# file: main.py
# =============================
import os
from typing import Dict, Any
from fastapi import FastAPI, Request, Header, HTTPException
from fastapi.responses import JSONResponse
from bom_agent import app as bom_graph
from memory import MongoMemory

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB", "bom_agent")

api = FastAPI(title="Agentic BOM Assistant")
mem = MongoMemory(MONGO_URI, DB_NAME)

# ---- Helpers ----
async def merge_params(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    return {k: new.get(k) or old.get(k) for k in ["project", "site", "station"]}

@api.post("/chat")
async def chat(request: Request, x_session_id: str = Header(default=None)):
    if not x_session_id:
        raise HTTPException(status_code=400, detail="Missing X-Session-Id header")

    body = await request.json()
    user_message: str = body.get("message", "").strip()
    explicit_params: Dict[str, Any] = body.get("params", {}) or {}

    await mem.ensure_session(x_session_id)
    await mem.add_message(x_session_id, "user", user_message)

    # Load memory params and merge with request params
    stored_params = await mem.get_params(x_session_id)
    params = await merge_params(stored_params, explicit_params)

    # Routing: if clearly a knowledge question, go to RAG; else BOM flow
    lower = user_message.lower()
    is_question = lower.startswith(("what", "how", "why", "where", "when", "who")) or lower.endswith("?")

    # Build initial state
    state = {"user_message": user_message, "params": params}

    if is_question:
        result = await bom_graph.ainvoke(state, config={"entry_point": "rag_qa"})
    else:
        result = await bom_graph.ainvoke(state)

    # Update memory with any new params captured during collect_params
    updated_params = result.get("params", params)
    final_params = await mem.upsert_params(x_session_id, updated_params)

    # If a BOM was created, save to Mongo mirror as well
    if result.get("bom"):
        await mem.save_bom(x_session_id, result["bom"])

    # Store assistant reply
    reply = result.get("response", "OK")
    await mem.add_message(x_session_id, "assistant", reply)

    return JSONResponse({
        "reply": reply,
        "params": final_params,
        "bom": result.get("bom"),
    })


import uvicorn

if __name__ == "__main__":
    uvicorn.run("main:api", host="0.0.0.0", port=8000, workers=1)
