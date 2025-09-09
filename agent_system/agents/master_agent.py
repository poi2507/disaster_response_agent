import json
import re
from typing import Any, Dict, List, Optional, TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from agent_system.prompts import ROUTER_PROMPT, FINALIZE_PROMPT

ToolName = Literal[
    "General_Chat_Tool",
    "RAG_Agent_Tool",
    "SQL_Agent_Tool",
    "News_Agent_Tool",
]

class AgentState(TypedDict, total=False):
    input: str
    chat_history: List[Dict[str, str]]
    selected_tool: Optional[ToolName]
    observation: Optional[str]
    output: Optional[str]
    tool_is_final: Optional[bool]

def _extract_first_json(text: str) -> Dict[str, Any]:
    text = re.sub(r"^```[a-zA-Z]*|```$", "", text.strip(), flags=re.M)  # 코드펜스 제거
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"Router returned no JSON: {text!r}")
    return json.loads(m.group(0))

class MasterAgent:
    """
    Router → Tool → (Finalize or END) 단일 패스.
    각 tool_map의 값은 .run(query:str)->str 을 구현해야 하며,
    도구가 자체적으로 최종 답을 생성하는 경우 `returns_final = True` 속성을 가질 수 있다.
    """
    def __init__(self, llm: HuggingFacePipeline, tool_map: Dict[ToolName, Any]):
        self.llm = llm
        self.tool_map = tool_map
        self.router_chain: Runnable = ChatPromptTemplate.from_template(ROUTER_PROMPT) | llm
        self.finalize_chain: Runnable = FINALIZE_PROMPT | llm
        self.app = self._build_graph()

    def _route(self, state: AgentState) -> AgentState:
        question = state["input"]
        history = state.get("chat_history", [])
        raw = self.router_chain.invoke({"question": question, "chat_history": history})
        try:
            obj = _extract_first_json(raw)
            tool = obj.get("tool")
            if tool not in self.tool_map:
                raise ValueError(f"Unknown tool: {tool}")
        except Exception:
            tool = "General_Chat_Tool"  # 파싱 실패/미지원 도구면 폴백
        return {"selected_tool": tool}

    def _run_tool(self, state: AgentState) -> AgentState:
        tool = state.get("selected_tool")
        question = state["input"]
        if tool not in self.tool_map:
            return {"observation": f"오류: 알 수 없는 도구 '{tool}'", "tool_is_final": True}

        try:
            obs = self.tool_map[tool].run(question)  # 모든 에이전트는 run(str)->str
            if obs is None:
                obs = ""
        except Exception as e:
            obs = f"오류: {e}"

        is_final = (tool == "General_Chat_Tool") or bool(getattr(self.tool_map[tool], "returns_final", False))
        return {"observation": str(obs), "tool_is_final": is_final}

    def _finalize(self, state: AgentState) -> AgentState:
        question = state["input"]
        context = state.get("observation", "") or ""
        out = self.finalize_chain.invoke({"question": question, "context": context})
        return {"output": out}

    @staticmethod
    def _should_finalize(state: AgentState) -> str:
        return "end" if state.get("tool_is_final") else "final"

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("route", self._route)
        g.add_node("run_tool", self._run_tool)
        g.add_node("finalize", self._finalize)
        g.set_entry_point("route")
        g.add_edge("route", "run_tool")
        g.add_conditional_edges("run_tool", self._should_finalize, {
            "final": "finalize",
            "end": END
        })
        g.add_edge("finalize", END)
        return g.compile()

    def invoke(self, question: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        state: AgentState = {"input": question, "chat_history": chat_history or []}
        out = self.app.invoke(state)
        return out.get("output") or out.get("observation", "")
