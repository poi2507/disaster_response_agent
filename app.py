# app.py (main Streamlit)
import streamlit as st
import time
import os
import re
import warnings
from datetime import datetime

import pandas as pd
import pydeck as pdk
from streamlit_geolocation import streamlit_geolocation

# --- 경고 메시지 비활성화 ---
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

# --- 프로젝트 모듈 ---
import config
from agent_system.agent_utils import setup_llm
from agent_system.agents.rag_agent import RAGAgent
from agent_system.agents.sql_agent import SQLAgent
from agent_system.agents.news_agent import NewsAgent
from agent_system.agents.master_agent import MasterAgent
from agent_system.agents.general_chat_agent import GeneralChatAgent

# --- 유틸(app_utils) ---
from app_utils import (
    # 위치 컨텍스트
    set_user_location,
    get_user_location,
    maybe_attach_location_to_question,
    # 지오코딩/날씨/뉴스/문자
    geocode_city,
    fetch_weather,
    fetch_disaster_news_titles,
    fetch_emergency_alert_top1,
)

# --- 로고 경로 (원하는 경로로 바꿔도 됨)
KT_LOGO_PATH = "https://upload.wikimedia.org/wikipedia/commons/thumb/f/f6/KT_Logo.svg/588px-KT_Logo.svg.png"  # 현재 올려준 이미지 경로
# 예: 프로젝트에 넣었다면 "assets/kt_logo.png" 로 교체
def header_with_logo(logo_path: str, title: str, subtitle: str, logo_width: int = 56):
    # 좌: 로고(좁게), 우: 텍스트(넓게)
    col_logo, col_text = st.columns([0.065, 0.935])
    with col_logo:
        # ✅ 고정 폭으로 렌더링 (경고 나는 use_column_width 쓰지 않음)
        st.image(logo_path, width=logo_width)
    with col_text:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:10px;">
                <h1 style="margin:0;font-weight:700;font-size:1.6rem;line-height:1.2;">
                    {title}
                </h1>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(subtitle)

# ===== 마크다운 유틸 =====
def escape_headings(md: str) -> str:
    """assistant 답변에서 헤딩을 무력화(일반 답변용)."""
    return re.sub(r'(?m)^(#{1,6})', r'\\\1', md or "")

def looks_like_structured_markdown(text: str) -> bool:
    """뉴스/리포트처럼 헤딩·리스트가 많은 구조화 마크다운인지 감지."""
    if not text:
        return False
    t = text.strip()
    if re.search(r"(?m)^\s*#{1,3}\s+\S", t):  # #, ##, ### 헤딩
        return True
    if re.search(r"(?m)^\s*\d+\.\s+\S", t):   # 1. 2. 번호목록
        return True
    if re.search(r"(?m)^\s*[-*]\s+\S", t):    # - 혹은 * 불릿
        return True
    return False

def normalize_news_markdown(text: str) -> str:
    """뉴스 요약 마크다운을 보기 좋게 정돈."""
    if not text:
        return ""
    s = text.strip()
    # '#제목' → '# 제목'
    s = re.sub(r"(?m)^(#{1,6})(\S)", r"\1 \2", s)
    # 섹션 헤딩 앞뒤 공백
    s = re.sub(r"(?m)^(##\s*\d+\.\s.*)$", r"\n\1\n", s)
    # 불릿 전 여백 확보
    s = re.sub(r"(?m)([^\n])\n(-\s)", r"\1\n\n\2", s)
    # # 타이틀 없으면 추가
    # if not re.match(r"^#\s", s):
    #     s = "# 오늘 재난 뉴스 요약\n\n" + s
    return s

# =========================================================
# 1) 에이전트 시스템 초기화
# =========================================================
@st.cache_resource
def load_system():
    print("--- [초기화] 시스템 초기화를 시작합니다 ---")
    llm = setup_llm(config.HF_MODEL_ID)
    if not llm:
        st.error("LLM 모델 로딩에 실패했습니다. 프로그램을 재시작해주세요.")
        return None

    rag_agent = RAGAgent(llm)
    sql_agent = SQLAgent(llm)
    news_agent = NewsAgent(llm)
    chat_agent = GeneralChatAgent(llm)
    chat_agent.returns_final = True

    tool_map = {
        "General_Chat_Tool": chat_agent,
        "RAG_Agent_Tool": rag_agent,
        "SQL_Agent_Tool": sql_agent,
        "News_Agent_Tool": news_agent,
    }
    master = MasterAgent(llm=llm, tool_map=tool_map)
    print("--- [초기화] 시스템 초기화 완료 ---")
    return master

# =========================================================
# 2) 페이지 설정 & 스타일
# =========================================================
st.set_page_config(page_title="재난 대응 AI 에이전트", page_icon="🤖", layout="wide")
st.markdown("""
<style>
:root { --chat-pad: .5rem; }
[data-testid="stSidebar"] .stTextInput > div > div input { font-size: 0.95rem; }

.card {
  padding: 1rem;
  border: 1px solid #e6e6e6;
  border-radius: 12px;
  box-shadow: 0 2px 8px rgba(0,0,0,.04);
  background: #fff;
}
.card h3 { margin: 0 0 .5rem 0; font-size: 1.05rem; }

[data-testid="stMarkdownContainer"] h1 {font-size:1.25rem; margin:.25rem 0;}
[data-testid="stMarkdownContainer"] h2 {font-size:1.12rem; margin:.25rem 0;}
[data-testid="stMarkdownContainer"] h3 {font-size:1.02rem; margin:.2rem 0;}
</style>
""", unsafe_allow_html=True)

# st.title("가장 가까운 안전신호, 믿음 (The Closest Safety Signal, Mi:dm)")
# st.caption("궁금한 재난 안전 정보를 물어보세요.")

header_with_logo(
    KT_LOGO_PATH,
    "가장 가까운 안전신호, 믿음 (The Closest Safety Signal, Mi:dm)",
    "궁금한 재난 안전 정보를 물어보세요."
)

# =========================================================
# 3) 사이드바: 옵션 + (작은) 위치 위젯
# =========================================================
with st.sidebar:
    st.subheader("🗺️ 대시보드 옵션")
    city = st.text_input("도시명(예: 서울특별시, 부산광역시, Jeju)", value="서울특별시", key="city")

    refresh = st.button("↻ 새로고침", use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📍 내 위치 (브라우저 권한 필요)")
    geo_res = streamlit_geolocation()  # 위치 요청 버튼

    # 현재 저장된 위치 요약(상단에 항상 표시)
    saved = get_user_location()

    if isinstance(geo_res, dict) and geo_res.get("latitude") is not None:
        my_lat = float(geo_res["latitude"])
        my_lon = float(geo_res["longitude"])
        acc = geo_res.get("accuracy")
        set_user_location(my_lat, my_lon, acc)   # ✅ 세션 저장
        saved = get_user_location()              # 갱신 반영

    if saved:
        st.metric("내 좌표", f"{saved['lat']:.5f}, {saved['lon']:.5f}", delta=(f"정확도 ±{saved.get('accuracy', 0):.0f} m" if saved.get('accuracy') else None))
        # 작게 보여주는 미니 맵(pydeck)
        df = pd.DataFrame({"lat": [saved["lat"]], "lon": [saved["lon"]]})
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=df,
            get_position="[lon, lat]",
            get_radius=80,
            radius_scale=2,
            pickable=False,
            get_fill_color=[200, 30, 0, 180],
        )
        view = pdk.ViewState(latitude=saved["lat"], longitude=saved["lon"], zoom=11, pitch=0, bearing=0)
        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=None), use_container_width=True, height=220)
        st.caption(f"저장시각: {saved['ts']}")
    else:
        st.caption("버튼을 눌러 현재 위치를 가져오세요.")

    st.markdown("---")
    st.caption("뉴스/재난문자는 안전데이터 포털 API, 날씨는 Open-Meteo를 사용합니다.")

if refresh:
    st.cache_data.clear()
    st.toast("캐시를 비웠습니다.", icon="🧽")

# =========================================================
# 4) 상단 대시보드: 날씨 / 오늘 뉴스 / 재난문자
# =========================================================
col1, col2, col3 = st.columns([1.0, 1.2, 1.0], gap="large")

# --- (1) 날씨 위젯 ---
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🌤️ 현재 날씨")
    loc = geocode_city(city)
    if not loc:
        st.info("도시를 찾을 수 없습니다. 다른 표기(영문/한글)를 시도해 주세요.")
    else:
        wx = fetch_weather(loc["lat"], loc["lon"])
        if not wx or "current_weather" not in wx:
            st.info("날씨 정보를 가져오지 못했습니다.")
        else:
            cw = wx["current_weather"]
            st.metric(
                label=f"{loc['name']} {loc['country']}",
                value=f"{cw.get('temperature')}°C",
                delta=f"풍속 {cw.get('windspeed')} m/s",
            )
            st.caption(f"날씨코드: {cw.get('weathercode')} · 업데이트: {cw.get('time')}")
    st.markdown('</div>', unsafe_allow_html=True)

# --- (2) 오늘 재난 뉴스(제목만) ---
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📰 오늘 재난 관련 뉴스 (제목)")
    titles = fetch_disaster_news_titles(limit=5)
    if not titles:
        st.info("오늘자 뉴스가 없거나 조회할 수 없습니다.")
    else:
        for i, t in enumerate(titles, 1):
            st.markdown(f"{i}. {t}")
    st.markdown('</div>', unsafe_allow_html=True)

# --- (3) 긴급재난문자 (최신 1건) ---
with col3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🚨 긴급재난문자 (최신)")
    alert = fetch_emergency_alert_top1()
    if not alert:
        st.info("오늘자 재난문자가 없거나 조회할 수 없습니다.")
    else:
        st.markdown(f"**시간**: {alert['time']}")
        st.markdown(f"**지역**: {alert['region']}")
        st.markdown(f"**내용**: {alert['content']}")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("")

# =========================================================
# 5) 채팅 영역
#    - 뉴스/리포트 형태 마크다운은 그대로 렌더, 일반 답변은 헤딩 무력화
#    - 대화 초기화 버튼: 채팅창 바로 위(우측 정렬)
# =========================================================
master_agent = load_system()

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "안녕하세요! 저는 재난 안전 정보를 알려주는 AI 에이전트입니다. 무엇을 도와드릴까요?"
    }]

# 과거 대화 렌더
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        content = message["content"]
        if message["role"] == "assistant" and looks_like_structured_markdown(content):
            st.markdown(normalize_news_markdown(content))
        elif message["role"] == "assistant":
            st.markdown(escape_headings(content))
        else:
            st.markdown(content)

# ✅ 대화 초기화 버튼 (채팅창 바로 위, 우측 정렬)
cc1, cc2 = st.columns([1, 0.18])
with cc2:
    clear_chat_main = st.button("🧹 대화 초기화", use_container_width=True)
if clear_chat_main:
    st.session_state.pop("messages", None)
    st.toast("대화 기록을 초기화했습니다.", icon="🧹")
    st.rerun()

# 입력 → 처리
if prompt := st.chat_input("질문을 입력해주세요..."):
    if master_agent:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # 필요 시 위치 컨텍스트 자동 주입
        augmented_prompt = maybe_attach_location_to_question(prompt)

        with st.chat_message("assistant"):
            with st.spinner("에이전트가 생각 중입니다..."):
                response = master_agent.invoke(
                    question=augmented_prompt,
                    chat_history=st.session_state.messages
                )
            # 스트리밍 느낌 출력
            message_placeholder = st.empty()
            full_response = ""
            for chunk in response.split():
                full_response += chunk + " "
                time.sleep(0.05)
                message_placeholder.markdown(
                    normalize_news_markdown(full_response)
                    if looks_like_structured_markdown(full_response)
                    else escape_headings(full_response)
                )
            # 최종 렌더
            final_render = (
                normalize_news_markdown(response)
                if looks_like_structured_markdown(response)
                else escape_headings(response)
            )
            message_placeholder.markdown(final_render)

        st.session_state.messages.append({"role": "assistant", "content": response})

# =========================================================
# 6) 푸터
# =========================================================
st.caption(f"마지막 갱신: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
