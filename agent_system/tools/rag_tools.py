# agent_system/tools/rag_tools.py

import pandas as pd
from tavily import TavilyClient

from langchain_community.document_loaders import DataFrameLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.tools import tool

from ..agent_utils import shorten_text # 상대 경로 import

def setup_rag_retriever(csv_path: str):
    """CSV 파일로부터 RAG 검색기를 설정합니다."""
    try:
        print("\n[RAG Tools] RAG 시스템 초기화 중...")
        df = pd.read_csv(csv_path)
        df.dropna(subset=['actRmks'], inplace=True)
        df = df.groupby('safety_cate')['actRmks'].apply('\n'.join).reset_index()
        df['Guidelines'] = df['safety_cate'] + '\n' + df['actRmks']

        loader = DataFrameLoader(df, page_content_column="Guidelines")
        documents = loader.load()

        embedding_model = HuggingFaceEmbeddings(
            model_name='jhgan/ko-sroberta-multitask',
            encode_kwargs={"normalize_embeddings": True}
        )
        vectorstore = FAISS.from_documents(documents, embedding_model)
        retriever = vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": 2, "score_threshold": 0.3}
        )
        print("[RAG Tools] RAG 시스템 초기화 완료.")
        return retriever
    except Exception as e:
        print(f"[RAG Tools] RAG 시스템 초기화 중 오류 발생: {e}")
        return None

def build_rag_tools(retriever: FAISS.as_retriever, tavily: TavilyClient):
    """
    [수정] retriever와 tavily 객체를 인자로 받아,
    그 인자를 사용하는 도구들을 동적으로 생성하여 반환합니다.
    """
    @tool
    def internal_knowledge_search(query: str) -> str:
        """내부 행동 매뉴얼 RAG 검색"""
        print(f"\n> 도구 실행: internal_knowledge_search(query='{query}')")
        # [수정] 전역 변수가 아닌, 인자로 받은 retriever를 사용합니다.
        if retriever is None:
            return "오류: RAG 시스템이 제대로 초기화되지 않았습니다."
        try:
            docs = retriever.invoke(query)
            context = "\n\n".join([f"- {getattr(d, 'page_content', '')}" for d in docs]) or "(검색 결과 없음)"
            return f"'{query}'에 대한 내부 메뉴얼 검색 결과:\n{context}"
        except Exception as e:
            return f"오류: RAG 검색 실패: {e}"

    @tool
    def internet_search(query: str) -> str:
        """내부 검색이 부족할 때 Tavily로 최신 정보를 웹 검색합니다."""
        print(f"\n> 도구 실행: internet_search(query='{query}')")
        try:
            # [수정] 전역 변수가 아닌, 인자로 받은 tavily를 사용합니다.
            resp = tavily.search(query=query, max_results=3)
            results = resp.get("results") or []
            bullets = []
            for r in results[:3]:
                title = (r.get("title") or "").strip()
                url = (r.get("url") or "").strip()
                snippet = shorten_text(r.get("content") or "", 280)
                bullets.append(f"- {title} — {url}\n  {snippet}")
            context = "\n".join(bullets) if bullets else "(검색 결과 없음)"
            return f"'{query}'에 대한 인터넷 검색 결과:\n{context}"
        except Exception as e:
            return f"오류: Tavily 검색 실패: {e}"

    return [internal_knowledge_search, internet_search]