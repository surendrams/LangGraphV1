from typing import Annotated, List
from typing_extensions import TypedDict, NotRequired, Literal
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

ActionType = Literal["tool", "gpt", "end"]

class ChatState(TypedDict):
    user_name: str
    messages: Annotated[List[BaseMessage], add_messages]
    last_action: NotRequired[ActionType]
    user_info: NotRequired[str]  # fetched by tool

