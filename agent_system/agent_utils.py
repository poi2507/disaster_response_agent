# agent_system/agent_utils.py
import torch
import json
import re
import ast
from typing import Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_huggingface import HuggingFacePipeline

def setup_llm(model_id: str) -> HuggingFacePipeline:
    """
    지정된 HuggingFace 모델을 로드하고 LangChain 파이프라인을 생성합니다.
    """
    print(f"LLM 모델 로딩 중: {model_id}")
    use_gpu = torch.cuda.is_available()

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float16 if use_gpu else torch.float32,
        device_map="auto" if use_gpu else None,
    )

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl.config.pad_token_id = tok.eos_token_id

    gen_pipe = pipeline(
        "text-generation",
        model=mdl,
        tokenizer=tok,
        max_new_tokens=512,
        do_sample=False,
        temperature=0.0,
        return_full_text=False,
    )
    print("LLM 로딩 완료.")
    return HuggingFacePipeline(pipeline=gen_pipe)

def parse_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    LLM 출력에서 '첫 번째로 완결된' 중괄호 객체를 스택으로 추출해 파싱합니다.
    - 마크다운 코드 블록(```json ... ```)을 먼저 제거합니다.
    - JSON 파싱 실패 시: (1) 트레일링 콤마 제거 → 재시도, (2) ast.literal_eval 보정.
    """
    if not text:
        print("오류: 빈 출력")
        return None

    # 코드펜스 제거
    match = re.search(r"```(json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        text = match.group(2)

    start = text.find('{')
    if start == -1:
        return None

    depth = 0
    end = -1
    for i, ch in enumerate(text[start:], start):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end == -1:
        return None

    candidate = text[start:end]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    fixed = re.sub(r',\s*([}\]])', r'\1', candidate)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    try:
        obj = ast.literal_eval(candidate)
        if isinstance(obj, dict):
            return obj
    except (ValueError, SyntaxError):
        pass

    print(f"오류: JSON 형식을 찾았지만, 문법이 올바르지 않습니다.\n원본: {candidate}")
    return None

def shorten_text(text: str, limit: int = 800) -> str:
    """텍스트를 지정된 길이로 줄입니다."""
    t = (text or "").strip()
    return t if len(t) <= limit else t[:limit].rstrip() + " …"
