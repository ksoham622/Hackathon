import operator
from typing import TypedDict, Annotated, Sequence, List, Dict, Any
from langchain_core.messages import BaseMessage

class GraphState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    intent: str
    direct_response: str
    plan: List[Dict[str, Any]]
    current_step: int
    error_trace: str
    retry_count: int
    final_output: str
    session_id: str