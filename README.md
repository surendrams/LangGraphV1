# =============================
# file: README.md (quick notes)
# =============================
"""
Run:
  uvicorn main:api --reload

Headers:
  X-Session-Id: some-user-or-session-id

POST /chat
{
  "message": "Create BOM for Project Alpha at Site West, Station 12",
  "params": {"project": null, "site": null, "station": null}
}

Behavior:
- Extracts params from message → fills memory slots → validates → creates BOM → persists.
- If message looks like a question, routes to RAG.
- Memory persists across turns via Mongo (messages + params + BOM log).

Swap stubs:
- validate_api, bom_api → call your real services
- db_postgres → implement PostgreSQL persistence (SQLAlchemy/psycopg)
- rag_retriever → wire to your vector retriever
"""