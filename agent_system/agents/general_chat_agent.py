# agent_system/agents/general_chat_agent.py

from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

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
