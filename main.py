import os
import warnings
import urllib3
from transformers import logging as hf_logging

import config
from agent_system.agent_utils import setup_llm
from agent_system.agents.rag_agent import RAGAgent
from agent_system.agents.sql_agent import SQLAgent
from agent_system.agents.news_agent import NewsAgent
from agent_system.agents.master_agent import MasterAgent
from langchain_huggingface import HuggingFacePipeline

# 로깅/경고 억제 (불필요한 경고 줄이기)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", module="transformers")

# 간단 General Chat Agent (모델 chat_template 직접 사용)
class GeneralChatAgent:
    def __init__(self, llm: HuggingFacePipeline):
        self.pipe = llm.pipeline
        self.model = self.pipe.model
        self.tok = self.pipe.tokenizer

    def run(self, query: str) -> str:
        print(f"--- [General] {query}")
        messages = [
            {"role": "system", "content": "친절하고 간결하게 답변하는 재난 대응 챗봇입니다."},
            {"role": "user", "content": query},
        ]
        input_ids = self.tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self.model.device)

        out = self.model.generate(
            input_ids,
            generation_config=self.model.generation_config,
            max_new_tokens=256,
            do_sample=False,
            eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.eos_token_id,
        )
        text = self.tok.decode(out[0], skip_special_tokens=True).strip()
        text = text.split("assistant")[-1].strip()
        return text

def main():
    # 1) LLM 로드
    llm = setup_llm(config.HF_MODEL_ID)
    if not llm:
        print("LLM 로드 실패")
        return

    # 2) 전문가 에이전트
    rag_agent = RAGAgent(llm)
    sql_agent = SQLAgent(llm)
    news_agent = NewsAgent(llm)
    chat_agent = GeneralChatAgent(llm)

    chat_agent.returns_final = True
    #sql_agent.returns_final = True
    #news_agent.returns_final = True
    #rag_agent.returns_final = True
    

    tool_map = {
        "General_Chat_Tool": chat_agent,
        "RAG_Agent_Tool": rag_agent,
        "SQL_Agent_Tool": sql_agent,
        "News_Agent_Tool": news_agent,
    }

    # 3) 마스터 에이전트
    master = MasterAgent(llm=llm, tool_map=tool_map)

    print("\n--- LangGraph 마스터 에이전트 준비 완료 ---")
    print("사용자 질문을 입력하세요 (종료: exit)")
    chat_history = []

    # 4) 대화 루프
    while True:
        try:
            q = input("사용자: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if q.lower() == "exit":
            print("종료합니다.")
            break

        ans = master.invoke(q, chat_history)
        chat_history.append({"role": "human", "content": q})
        chat_history.append({"role": "ai", "content": ans})
        print(f"에이전트: {ans}\n")

if __name__ == "__main__":
    main()
