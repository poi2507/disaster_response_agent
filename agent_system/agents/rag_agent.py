# --- sys.path 부트스트랩: 파일 최상단에 추가 ---
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from typing import Any, Dict, List, Literal
from pydantic import BaseModel, Field, ValidationError
from tavily import TavilyClient
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFacePipeline

import config
from agent_system.agent_utils import parse_json_from_text
from agent_system.prompts import RAG_ROUTER_PROMPT, RAG_SYNTHESIS_PROMPT
from agent_system.tools.rag_tools import setup_rag_retriever, build_rag_tools

class ToolCall(BaseModel):
    tool: Literal["internal_knowledge_search", "internet_search", "final_answer"]
    args: Dict[str, Any] = Field(default_factory=dict)

class RAGAgent:
    def __init__(self, llm_pipeline: HuggingFacePipeline):
        self.llm = llm_pipeline
        self.tavily = TavilyClient(api_key=config.TAVILY_API_KEY)
        self.retriever = setup_rag_retriever(config.ACTION_GUIDELINES_CSV)
        self.tools = build_rag_tools(self.retriever, self.tavily)
        self.tool_map = {t.name: t for t in self.tools}
        self._setup_chains()

    def _setup_chains(self):
        router_prompt = ChatPromptTemplate.from_template(RAG_ROUTER_PROMPT).partial(
            # 예시 프리필 (도움되는 힌트)
            # LLM이 JSON 형식만 내도록 유도
        )
        self.router_chain = router_prompt | self.llm | RunnableLambda(parse_json_from_text)

        synthesis_prompt = ChatPromptTemplate.from_template(RAG_SYNTHESIS_PROMPT)
        self.synthesis_chain = synthesis_prompt | self.llm | StrOutputParser()

    def _is_success(self, text: str) -> bool:
        if not isinstance(text, str): 
            return False
        t = text.lower()
        return (len(t.strip()) > 0) and ("(검색 결과 없음)" not in t and "오류:" not in t and "검색 실패" not in t)

    def run(self, user_input: str, max_steps: int = 3):
        agent_scratchpad: List[str] = []

        for step in range(max_steps):
            print(f"\n--- [재난 에이전트 단계 {step + 1}] ---")
            raw_output = self.router_chain.invoke({
                "input": user_input,
                "agent_scratchpad": "\n".join(agent_scratchpad)
            })

            try:
                tool_call = ToolCall.model_validate(raw_output or {})
            except ValidationError:
                tool_call = ToolCall(tool="internal_knowledge_search", args={"query": user_input})

            if tool_call.tool == "final_answer":
                break

            tool_to_use = self.tool_map.get(tool_call.tool)
            if tool_to_use:
                observation = tool_to_use.invoke(tool_call.args)
                agent_scratchpad.append(f"Thought: {tool_call.tool} 호출\nObservation:\n{observation}")
                if self._is_success(observation):
                    break
            else:
                agent_scratchpad.append(f"오류: '{tool_call.tool}'은(는) 유효한 도구가 아닙니다.")

        print("\n--- [재난 에이전트 최종 답변 생성] ---")
        final_answer = self.synthesis_chain.invoke({
            "input": user_input,
            "agent_scratchpad": "\n\n".join(agent_scratchpad) if agent_scratchpad else "(수집된 정보 없음)"
        })
        return final_answer

if __name__ == "__main__":
    import sys, os
    import pandas as pd
    from agent_system.agent_utils import setup_llm

    # 1) 테스트 질문 결정 (CLI 인자 우선)
    query = " ".join(sys.argv[1:]).strip() or "태풍 발생 시 행동요령 요약해줘"

    # 2) 사전 점검: CSV/키 상태 출력
    print("\n[RAGAgent Self-Test]")
    print(" - CSV path:", config.ACTION_GUIDELINES_CSV)
    print(" - CSV exists?:", os.path.exists(config.ACTION_GUIDELINES_CSV))
    if os.path.exists(config.ACTION_GUIDELINES_CSV):
        try:
            cols = pd.read_csv(config.ACTION_GUIDELINES_CSV, nrows=0).columns.tolist()
            print(" - CSV columns:", cols)
        except Exception as e:
            print(" - CSV read failed:", e)
    print(" - Tavily API key set?:", bool(config.TAVILY_API_KEY))

    # 3) LLM 로딩 → 에이전트 생성 → 실행
    try:
        llm = setup_llm(config.HF_MODEL_ID)
        agent = RAGAgent(llm)
        print("\n[RUN] ", query)
        out = agent.run(query)
        print("\n=== 최종 출력 ===")
        print(out)
    except KeyboardInterrupt:
        print("\n중단되었습니다.")
    except Exception as e:
        # 4) 실패 시 원인 힌트
        print("\n[에러] RAGAgent 단일 테스트 실패:", repr(e))
        print(" - 확인하세요:")
        print("   1) .env의 HF_MODEL_ID/TAVILY_API_KEY 설정")
        print("   2) ActionGuidelines.csv에 'actRmks', 'safety_cate' 컬럼 존재 여부")
        print("   3) GPU/메모리 여유 및 모델 로드 실패 여부")
