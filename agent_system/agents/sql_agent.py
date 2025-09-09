import re
import pandas as pd
from typing import Optional
from sqlalchemy import text as sa_text
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
from agent_system.tools.sql_tools import setup_database
from agent_system.prompts import FEWSHOTS_SQL
from app_utils import get_user_coords  # 좌표 헬퍼

# DB 준비
ENGINE, DB_SCHEMA = setup_database(
    config.DB_FILE, config.EMERGENCY_SHELTER_CSV, config.HOSPITAL_DIRECTORY_CSV
)

class SQLAgent:
    """LLM으로 SQL 생성 → SQLite 실행 → 요약. 단일 패스."""

    def __init__(self, llm_pipeline: HuggingFacePipeline):
        self.llm = llm_pipeline
        self.engine = ENGINE
        self.db_schema = DB_SCHEMA
        self._build_chains()

    # -------------------------
    # Prompt chains
    # -------------------------
    def _build_chains(self):
        # 규칙 강화: 플레이스홀더 금지(숫자 상수만), 위치 없으면 무시
        self.sql_prompt = ChatPromptTemplate.from_template(
            "너는 SQLite 전문가다. 아래 스키마와 예시, 질문을 참고해 "
            "**정확한 SQLite SELECT 한 문장만** 만들어라. 다른 말 금지.\n\n"
            "스키마:\n{schema}\n\n"
            "예시:\n{fewshots}\n\n"
            "{error_note}"
            "유저 위치 정보(있으면 사용, 없으면 무시): lat={user_lat}  lon={user_lon}\n"
            "규칙: 출력 SQL에는 {{user_lat}}/{{user_lon}} 같은 플레이스홀더를 절대 쓰지 말고, 숫자 상수만 사용하라.\n\n"
            "질문: {question}\n\n"
            "SQL:"
        )
        self.sql_chain = self.sql_prompt | self.llm | StrOutputParser()

        self.sum_prompt = ChatPromptTemplate.from_template(
            "아래 '표 데이터'만 근거로 한국어 정답 문장만 출력하라.\n"
            "- 질문/데이터를 다시 제시하거나 라벨을 붙이지 말 것 (예: '사용자 질문:', '표 데이터:', '시스템 응답:' 금지).\n"
            "- 접두/접미 문구(예: '요약:', '답변:') 및 마크다운/코드블록 모두 금지.\n"
            "- 표에 없는 정보는 추측하지 말 것.\n"
            "- 결과가 없으면 정확히 '조회 결과가 없습니다'만 출력.\n"
            "질문: {question}\n\n"
            "표 데이터:\n{table}\n\n"
            "요약:"
        )
        self.sum_chain = self.sum_prompt | self.llm | StrOutputParser()

    # -------------------------
    # Few-shots 렌더링 & 보정
    # -------------------------
    def _render_fewshots(self, user_lat: Optional[float], user_lon: Optional[float]) -> str:
        """
        좌표가 있으면 FEWSHOTS_SQL의 {user_lat}/{user_lon}를 숫자로 치환.
        좌표가 없으면 해당 줄(플레이스홀더 포함된 줄)만 깔끔히 제거.
        """
        fs = FEWSHOTS_SQL
        if isinstance(user_lat, (int, float)) and isinstance(user_lon, (int, float)):
            return fs.format(user_lat=f"{user_lat:.6f}", user_lon=f"{user_lon:.6f}")
        # 좌표가 없으면 위치 예시 줄 제거
        lines = []
        for ln in fs.splitlines():
            if "{user_lat}" in ln or "{user_lon}" in ln:
                continue
            lines.append(ln)
        return "\n".join(lines)

    def _fix_mul_typo(self, sql: str) -> str:
        """모델이 ')(` 형태로 곱셈 기호를 빠뜨린 경우 보정: ')(` → ')*('"""
        return re.sub(r"\)\s*\(", ")*(", sql)

    def _sanitize_placeholders(self, sql: str, user_lat: Optional[float], user_lon: Optional[float]) -> str:
        """
        혹시라도 모델이 {user_lat}/{user_lon}을 그대로 내보내면 숫자로 치환.
        좌표가 없는데 플레이스홀더가 남아있으면 오류 반환.
        """
        has_lat = "{user_lat}" in sql
        has_lon = "{user_lon}" in sql
        if not (has_lat or has_lon):
            return sql
        if isinstance(user_lat, (int, float)) and isinstance(user_lon, (int, float)):
            sql = sql.replace("{user_lat}", f"{user_lat:.6f}").replace("{user_lon}", f"{user_lon:.6f}")
            return sql
        raise ValueError("위치 정보가 없는데 좌표 플레이스홀더가 SQL에 포함되었습니다.")

    # -------------------------
    # SQL 생성/실행/요약
    # -------------------------
    @staticmethod
    def _extract_first_select(sql_text: str) -> str:
        """코드펜스/설명 제거, 첫 번째 SELECT…; 만 추출."""
        s = sql_text.strip()
        s = re.sub(r"^```[\s\S]*?\n", "", s)
        s = re.sub(r"```$", "", s)
        m = re.search(r"(?is)(select\b[\s\S]*?;)", s)
        if not m:
            raise ValueError("SELECT 문을 찾지 못했습니다.")
        return m.group(1).strip()

    @staticmethod
    def _ensure_select_and_limit(sql: str, default_limit: int = 200) -> str:
        """SELECT만 허용, LIMIT 없으면 추가."""
        s = sql.strip().rstrip(";")
        if not re.match(r"(?is)^\s*select\b", s):
            raise ValueError("SELECT 문만 허용됩니다.")
        if not re.search(r"(?is)\blimit\s+\d+\b", s):
            s = f"{s} LIMIT {default_limit}"
        return s + ";"

    def _execute(self, sql: str) -> str:
        if not self.engine:
            return "오류: 데이터베이스가 초기화되지 않았습니다."
        try:
            sql_to_run = self._ensure_select_and_limit(sql)
            with self.engine.connect() as con:
                df = pd.read_sql(sa_text(sql_to_run), con)
            return df.to_string(index=False) if not df.empty else "(조회 결과 없음)"
        except Exception as e:
            return f"오류: {e}"

    def _generate_sql(
        self,
        question: str,
        prev_error: Optional[str] = None,
        user_lat: Optional[float] = None,
        user_lon: Optional[float] = None,
    ) -> str:
        error_note = f"[이전 오류]\n{prev_error}\n\n" if prev_error else ""
        lat_val = f"{user_lat:.6f}" if isinstance(user_lat, (int, float)) else ""
        lon_val = f"{user_lon:.6f}" if isinstance(user_lon, (int, float)) else ""

        fewshots_rendered = self._render_fewshots(user_lat, user_lon)

        raw = self.sql_chain.invoke(
            {
                "schema": self.db_schema,
                "fewshots": fewshots_rendered,   # 좌표가 숫자로 치환된 예시만 전달
                "error_note": error_note,
                "question": question,
                "user_lat": lat_val,
                "user_lon": lon_val,
            }
        )
        sql = self._extract_first_select(raw)
        # 안전 보정
        sql = self._sanitize_placeholders(sql, user_lat, user_lon)
        sql = self._fix_mul_typo(sql)
        return sql

    def _summarize(self, question: str, table_text: str) -> str:
        return self.sum_chain.invoke({"question": question, "table": table_text})

    def run(self, user_question: str) -> str:
        print("\n[SQLAgent] 1) SQL 생성")
        # 매 호출마다 최신 좌표 반영
        user_lat, user_lon = get_user_coords()
        try:
            sql = self._generate_sql(user_question, user_lat=user_lat, user_lon=user_lon)
        except Exception as e:
            return f"SQL 생성 실패: {e}"

        print("[SQLAgent] 2) 실행")
        result = self._execute(sql)

        if str(result).startswith("오류:"):
            print("[SQLAgent] 2-1) 오류 감지 → 재생성 시도")
            try:
                sql2 = self._generate_sql(
                    user_question,
                    prev_error=result,
                    user_lat=user_lat,
                    user_lon=user_lon,
                )
                result2 = self._execute(sql2)
                if str(result2).startswith("오류:"):
                    return f"{result2}\n\n[생성된 SQL]\n{sql2}"
                sql = sql2
                result = result2
            except Exception as e:
                return f"SQL 재생성 실패: {e}\n\n[이전 오류]\n{result}\n\n[생성된 SQL]\n{sql}"

        print("[SQLAgent] 3) 요약 생성")
        try:
            return self._summarize(user_question, result)
        except Exception as e:
            return f"(요약 실패) 원본 결과를 반환합니다.\n\n{result}"

