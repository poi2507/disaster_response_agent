from typing import Any, Dict, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFacePipeline

from agent_system.agent_utils import parse_json_from_text
from agent_system.prompts import NEWS_ROUTER_PROMPT, NEWS_SYNTHESIS_PROMPT
from agent_system.tools.news_tools import build_news_tools

class NewsToolCall(BaseModel):
    tool: Literal["fetch_yonhap_news", "fetch_emergency_alerts", "final_answer"]
    args: Dict[str, Any] = Field(default_factory=dict)

class NewsAgent:
    def __init__(self, llm_pipeline: HuggingFacePipeline):
        self.llm = llm_pipeline
        self.tools = build_news_tools()
        self.tool_map = {t.name: t for t in self.tools}
        self._setup_chains()

    def _setup_chains(self):
        router_prompt = ChatPromptTemplate.from_template(NEWS_ROUTER_PROMPT)
        self.router_chain = router_prompt | self.llm | RunnableLambda(parse_json_from_text)

        synthesis_prompt = ChatPromptTemplate.from_template(NEWS_SYNTHESIS_PROMPT)
        self.synthesis_chain = synthesis_prompt | self.llm | StrOutputParser()

    def run(self, user_input: str):
        print(f"\n--- [뉴스 에이전트 단계 1: 라우팅] ---")
        raw_output = self.router_chain.invoke({"user_input": user_input})

        try:
            tool_call = NewsToolCall.model_validate(raw_output or {})
        except ValidationError:
            tool_call = NewsToolCall(tool="fetch_yonhap_news", args={"query": user_input})

        observation = ""
        if tool_call.tool in self.tool_map:
            print(f"--- [뉴스 에이전트 단계 2: 정보 수집] ---")
            selected_tool = self.tool_map[tool_call.tool]
            observation = selected_tool.invoke(tool_call.args)

        print(f"--- [뉴스 에이전트 단계 3: 최종 답변 생성] ---")
        final_answer = self.synthesis_chain.invoke({
            "input": user_input,
            "agent_scratchpad": observation
        })
        return final_answer
