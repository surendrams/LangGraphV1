# =============================
# file: memory.py
# =============================
from __future__ import annotations
from typing import Any, Dict, List, Optional
from datetime import datetime
from motor.motor_asyncio import AsyncIOMotorClient

class MongoMemory:
    """
    Simple Mongo-backed memory for multi-turn chat + param slots per session.
    Collections used:
      - sessions: { _id: session_id, created_at }
      - messages: { session_id, role, content, ts }
      - params:   { session_id, values: {project, site, station}, updated_at }
      - bom:      { session_id, bom_id, payload, created_at }
    """
    def __init__(self, mongo_uri: str, db_name: str = "bom_agent"):
        self.client = AsyncIOMotorClient(mongo_uri)
        self.db = self.client[db_name]
        self.sessions = self.db["sessions"]
        self.messages = self.db["messages"]
        self.params = self.db["params"]
        self.boms = self.db["bom"]

    async def ensure_session(self, session_id: str) -> None:
        await self.sessions.update_one(
            {"_id": session_id},
            {"$setOnInsert": {"_id": session_id, "created_at": datetime.utcnow()}},
            upsert=True,
        )

    async def add_message(self, session_id: str, role: str, content: str) -> None:
        await self.messages.insert_one({
            "session_id": session_id,
            "role": role,
            "content": content,
            "ts": datetime.utcnow(),
        })

    async def get_history(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        cursor = self.messages.find({"session_id": session_id}).sort("ts", 1).limit(limit)
        return [
            {"role": m.get("role", "user"), "content": m.get("content", "")}
            async for m in cursor
        ]

    async def get_params(self, session_id: str) -> Dict[str, Optional[str]]:
        doc = await self.params.find_one({"session_id": session_id})
        if not doc:
            return {"project": None, "site": None, "station": None}
        values = doc.get("values", {})
        return {
            "project": values.get("project"),
            "site": values.get("site"),
            "station": values.get("station"),
        }

    async def upsert_params(self, session_id: str, new_values: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
        current = await self.get_params(session_id)
        merged = {**current, **{k: v for k, v in new_values.items() if v}}
        await self.params.update_one(
            {"session_id": session_id},
            {"$set": {"values": merged, "updated_at": datetime.utcnow()}},
            upsert=True,
        )
        return merged

    async def save_bom(self, session_id: str, bom_doc: Dict[str, Any]) -> str:
        doc = {
            "session_id": session_id,
            "bom_id": bom_doc.get("bom_id"),
            "payload": bom_doc,
            "created_at": datetime.utcnow(),
        }
        res = await self.boms.insert_one(doc)
        return str(res.inserted_id)

