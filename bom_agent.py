from typing import Dict, Any, Optional
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain.tools import tool
from langgraph.graph import StateGraph, END

# --------- LLM (Anthropic) ---------
llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0)

# --------- Helper: extract params from free text ---------
async def extract_params_from_text(text: str) -> Dict[str, Optional[str]]:
    """Use LLM to pull {project, site, station} if present in user text."""
    sys = (
        "You extract structured fields from user text. Return ONLY a JSON object with keys: "
        "project, site, station. Use null if unknown."
    )
    prompt = (
        f"User text: {text}\n"
        "Return JSON: {\"project\": string|null, \"site\": string|null, \"station\": string|null}"
    )
    msg = await llm.ainvoke([("system", sys), HumanMessage(content=prompt)])
    import json
    try:
        data = json.loads(msg.content)
        return {
            "project": data.get("project"),
            "site": data.get("site"),
            "station": data.get("station"),
        }
    except Exception:
        return {"project": None, "site": None, "station": None}

# --------- TOOL STUBS (replace with real implementations) ---------
@tool
def validate_api(params: Dict[str, str]) -> Dict[str, Any]:
    """Validate project/site/station via external API. Returns {valid: bool, message: str}."""
    if all(params.values()):
        return {"valid": True, "message": "Parameters valid"}
    return {"valid": False, "message": "Missing/invalid parameter(s)"}

@tool
def bom_api(params: Dict[str, str]) -> Dict[str, Any]:
    """Create BOM via external API. Returns {bom_id: str, details: {...}}."""
    return {
        "bom_id": "BOM-" + "-".join([params.get("project", "X"), params.get("site", "Y"), params.get("station", "Z")]),
        "details": params,
    }

@tool
def db_postgres(bom: Dict[str, Any]) -> str:
    """Persist BOM to PostgreSQL. Replace with psycopg/SQLAlchemy."""
    return f"Persisted BOM {bom.get('bom_id')} to PostgreSQL"

@tool
def rag_retriever(query: str) -> str:
    """Answer from document store (plug in LangChain retriever over your vectors)."""
    return f"(stub) Answer from docs for: {query}"

# --------- Graph State ---------
class AgentState(dict):
    """Holds running state for LangGraph nodes."""
    # expected keys: user_message:str, params:dict, validation:dict, bom:dict, response:str, next:str
    pass

# --------- Nodes ---------
async def collect_params(state: AgentState) -> AgentState:
    params = state.get("params", {}) or {"project": None, "site": None, "station": None}
    # try to fill from latest user message
    if state.get("user_message"):
        extracted = await extract_params_from_text(state["user_message"])
        params = {k: params.get(k) or extracted.get(k) for k in ["project", "site", "station"]}
    missing = [k for k, v in params.items() if not v]
    if missing:
        return AgentState({
            **state,
            "params": params,
            "response": f"Please provide: {', '.join(missing)}",
        })
    return AgentState({**state, "params": params})

async def validate_params(state: AgentState) -> AgentState:
    result = validate_api.invoke(state["params"])  # sync tool
    if not result.get("valid"):
        return AgentState({**state, "validation": result, "next": "collect_params", "response": result.get("message")})
    return AgentState({**state, "validation": result})

async def plan_bom(state: AgentState) -> AgentState:
    if state.get("validation", {}).get("valid"):
        return AgentState({**state, "next": "create_bom"})
    return AgentState({**state, "next": "collect_params"})

async def create_bom(state: AgentState) -> AgentState:
    bom = bom_api.invoke(state["params"])  # sync tool
    return AgentState({**state, "bom": bom})

async def save_bom(state: AgentState) -> AgentState:
    # You may persist to Postgres here via tool; also mirror to Mongo in FastAPI layer.
    _ = db_postgres.invoke(state["bom"])  # stub
    return AgentState({**state, "response": f"BOM created: {state['bom'].get('bom_id')}"})

async def rag_qa(state: AgentState) -> AgentState:
    answer = rag_retriever.invoke(state["user_message"])  # sync tool
    return AgentState({**state, "response": answer})

# --------- Build Graph ---------
workflow = StateGraph(AgentState)
workflow.add_node("collect_params", collect_params)
workflow.add_node("validate_params", validate_params)
workflow.add_node("plan_bom", plan_bom)
workflow.add_node("create_bom", create_bom)
workflow.add_node("save_bom", save_bom)
workflow.add_node("rag_qa", rag_qa)

workflow.add_edge("collect_params", "validate_params")
workflow.add_edge("validate_params", "plan_bom")
workflow.add_conditional_edges(
    "plan_bom",
    lambda s: s.get("next", "collect_params"),
    {"collect_params": "collect_params", "create_bom": "create_bom"},
)
workflow.add_edge("create_bom", "save_bom")
workflow.add_edge("save_bom", END)
workflow.add_edge("rag_qa", END)
workflow.set_entry_point("collect_params")

app = workflow.compile()

