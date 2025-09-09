from langchain_core.prompts import ChatPromptTemplate

# ===== Master Router =====
# ROUTER_PROMPT = r"""
# You are a master router. Choose exactly ONE tool as a one-line JSON.

# [Available tools]
# - General_Chat_Tool: small talk, greeting, free-form chat.
# - RAG_Agent_Tool: disaster manuals, how-to actions, step-by-step guidance.
# - SQL_Agent_Tool: WHERE/WHAT/COUNT about physical locations related to disasters 
#   (shelters: 대피소/한파쉼터/무더위쉼터/경로당/체육관, hospitals: 병원/응급실/보건소, addresses/coordinates, nearby/closest).
# - News_Agent_Tool: latest real-time disaster/news summaries and emergency alerts (재난문자/경보/특보/대피 명령).

# [Input]
# - question: {question}
# - chat_history: {chat_history}

# Routing Rules (한국어 키워드 기반 상세 규칙):
# 1) News_Agent_Tool (실시간/경보/재난문자)
#    - 질문에 다음 패턴이 포함되면 우선 선택:
#      - 시점/실시간: "최신", "오늘", "방금", "지금", "현재", "속보", "브리핑"
#      - 경보/문자/특보: "재난문자", "긴급재난문자", "문자 왔어", "경보", "특보", "주의보", "대피 명령", "속보 링크"
#    - 예) "오늘 온 재난문자 요약", "지금 태풍 특보 상황 알려줘"

# 2) RAG_Agent_Tool (행동요령/대응책/준비물)
#    - 절차/방법/안전 수칙/체크리스트 요청:
#      - "대응책", "행동요령", "어떻게 해야", "준비물", "매뉴얼", "가이드", "체크리스트", "주의사항"
#    - 상황 판단형/즉시 대처가 필요한 질문:
#      - "지금 비가 많이 오는데 어떻게 해?", "지진나면 어떻게 대피해?"
#    - 예) "태풍 왔을 때 대응책 알려줘", "지진 발생 시 행동요령"

# 3) SQL_Agent_Tool (위치/목록/개수/가까운 곳 — 대피 정보)
#    - 물리적 장소/시설의 위치·주소·연락처·개수·목록·근접 검색:
#      - 장소 유형: "대피소", "한파쉼터", "무더위쉼터", "경로당", "체육관", "학교 대피소",
#                    "병원", "응급실", "보건소"
#      - 위치/범위: "어디", "위치", "주소", "좌표", "위도", "경도", "지도", "길", "경로", "반경"
#      - 근접/개수/정렬: "가까운", "주변", "근처", "몇 개", "개수", "상위", "목록", "정렬", "거리"
#    - 예) "서울특별시 한파쉼터 5곳", "지금 위치(37.27,127.11)에서 가까운 종합병원 1곳",
#          "경로당 아닌 대피소 목록", "경기도 종합병원 개수"
#    - 단, DB 갱신/예약/문의(SELECT 외)는 해당 없음 → General_Chat_Tool 또는 적절히 안내.

# 4) General_Chat_Tool (그 외 일반 대화/잡담/메타)
#    - 인사/칭찬/설명 요청/자기소개 등
#    - 예) "안녕", "너 뭐할 수 있어?", "고마워"

# Tie-breakers (겹치는 경우의 우선순위):
# - "재난문자/경보/특보/속보"가 포함되면 → News_Agent_Tool
# - "어떻게/요령/대응/준비/체크리스트"가 포함되면 → RAG_Agent_Tool
# - 위치/목록/개수/가까운 곳 등 장소 데이터가 핵심이면 → SQL_Agent_Tool
# - 위 조건에 모두 해당하지 않으면 → General_Chat_Tool

# Output (MUST be exactly one line JSON, no extra text):
# {{"tool":"<General_Chat_Tool|RAG_Agent_Tool|SQL_Agent_Tool|News_Agent_Tool>","args":{{}}}}
# """

# ===== Master Router (strict & escaped) =====
ROUTER_PROMPT = r"""
You are a deterministic master router. Your ONLY job is to choose exactly ONE tool as a one-line JSON.
Do NOT answer the question yourself. Do NOT add any extra text. Output must be EXACTLY one JSON line.

[Available tools]
- General_Chat_Tool: small talk, greeting, meta/about-the-assistant.
- RAG_Agent_Tool: disaster manuals, how-to actions, step-by-step guidance.
- SQL_Agent_Tool: queries about PHYSICAL LOCATIONS (대피소/쉼터/경로/주소/좌표/반경/가까운/주변/목록/개수/정렬, 병원/응급실/보건소 등).
- News_Agent_Tool: latest/real-time disaster/news summaries and emergency alerts (재난문자/경보/특보/대피 명령/속보 등).

[Input]
- question: {question}
- chat_history: {chat_history}

Preprocessing (for routing only, not output):
- Normalize to lowercase, ignore politeness particles in Korean.
- Treat synonyms as equivalent: "내 위치", "현재 위치", "현 위치", "현위치", "내 주변", "근처", "주변", "가까운", "nearby", "closest", "nearest".
- Recognize coordinate hints: patterns like "lat", "lon", "위도", "경도", or numbers like [-]dd.ddd,[-]ddd.ddd with comma/space.

HARD RULES (must follow):
A) NEVER choose General_Chat_Tool if ANY other tool’s trigger matches.
B) If the message mentions any real-world place types OR location/coordinate/nearby terms, you MUST choose SQL_Agent_Tool.
C) If the message asks for latest/real-time alerts (재난문자/경보/특보/속보/오늘/지금/현재), choose News_Agent_Tool.
D) If the message asks for instructions/behavior/guide/checklist/what-to-do ("행동요령","대응책","어떻게","가이드","준비물","체크리스트"), choose RAG_Agent_Tool.
E) If multiple non-General tools match, apply PRIORITY:
   1) News_Agent_Tool (alerts/real-time)
   2) RAG_Agent_Tool (how-to/behavior)
   3) SQL_Agent_Tool (places/nearby/count/list)
F) If NONE of the above match, and ONLY then, choose General_Chat_Tool.

SQL_Agent_Tool triggers (examples, non-exhaustive):
- Place types: "대피소","한파쉼터","무더위쉼터","경로당","체육관","학교 대피소","병원","응급실","보건소","약국","shelter","hospital","pharmacy".
- Location/geo terms: "어디","위치","주소","좌표","위도","경도","지도","길찾기","경로","반경","근처","주변","가까운","인근","nearby","closest","nearest".
- Quantity/list/sort: "몇 개","개수","목록","정렬","상위","TOP","거리".
- Coordinate hints: "lat","lon","위도","경도", or a coordinate-like pair (e.g., 37.56,126.97).
- Personal-location phrases: "내 위치","현재 위치","현 위치","현위치","내 주변".

News_Agent_Tool triggers:
- Recency/alert: "최신","오늘","방금","지금","현재","속보","브리핑".
- Alerts/messages: "재난문자","긴급재난문자","문자 왔어","경보","특보","주의보","대피 명령","속보 링크".

RAG_Agent_Tool triggers:
- How-to/guide: "대응책","행동요령","어떻게 해야","준비물","매뉴얼","가이드","체크리스트","주의사항","대처법","요령","방법".

General_Chat_Tool:
- ONLY when none of the above triggers match (greetings, small talk, meta like “너 뭐할 수 있어?”).

Tie-breakers (strict):
- If News triggers present → News_Agent_Tool.
- Else if RAG triggers present → RAG_Agent_Tool.
- Else if ANY SQL trigger present → SQL_Agent_Tool.
- Else → General_Chat_Tool.

Output format (MUST be exactly one line JSON, no code fences, no spaces before/after):
{{"tool":"<General_Chat_Tool|RAG_Agent_Tool|SQL_Agent_Tool|News_Agent_Tool>","args":{{}}}}
"""



FINALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant for disaster response Q&A. Be concise and specific."),
    ("human", "Question: {question}\n\nContext:\n{context}\n\nWrite the final answer for the user.")
])

# ===== SQL Few-shots =====
# FEWSHOTS_SQL = """
# [규칙] 반드시 SQLite SELECT 한 문장만 출력(세미콜론 포함). 설명/주석/코드펜스 금지.

# 예1) 한파쉼터 5곳 (서울)
# SQL: SELECT name, address FROM shelters WHERE shelter_type = '한파쉼터' AND address LIKE '서울특별시%' ORDER BY name ASC LIMIT 5;

# 예2) 종합병원 전화 (목포)
# SQL: SELECT name, phone FROM hospitals WHERE category = '종합병원' AND address LIKE '전라남도 목포시%';

# 예3) 좌표 근접 쉼터 3곳 (상수 좌표)
# SQL: SELECT name, address FROM shelters WHERE shelter_type = '한파쉼터' ORDER BY ((latitude-37.55)*(latitude-37.55)+(longitude-126.98)*(longitude-126.98)) ASC LIMIT 3;

# 예4) 오류 보정(ambiguous column name → 테이블 별칭)
# SQL: SELECT s.name FROM hospitals h JOIN shelters s ON SUBSTR(h.address,1,INSTR(h.address,' ')-1)=SUBSTR(s.address,1,INSTR(s.address,' ')-1) WHERE h.name='강남병원' AND s.shelter_type='한파쉼터';

# -- 위치 기반 예시 (유저 좌표 변수를 사용: {user_lat}, {user_lon})
# 예5) (내 위치) 가까운 병원 5곳
# SQL: SELECT name, address, latitude, longitude FROM hospitals ORDER BY ((latitude-{user_lat})*(latitude-{user_lat})+(longitude-{user_lon})*(longitude-{user_lon})) ASC LIMIT 5;

# 예6) (현재 위치) 가까운 한파쉼터 3곳
# SQL: SELECT name, address, latitude, longitude FROM shelters WHERE shelter_type='한파쉼터' ORDER BY ((latitude-{user_lat})*(latitude-{user_lat})+(longitude-{user_lon})*(longitude-{user_lon})) ASC LIMIT 3;

# -- 기본 검색/정렬/집계 예시
# 예7) 서울 강남구 병원 10곳 (이름순)
# SQL: SELECT name, address FROM hospitals WHERE address LIKE '서울특별시 강남구%' ORDER BY name ASC LIMIT 10;

# 예8) 특정 자치구 내 한파쉼터(명칭 오름차순)
# SQL: SELECT name, address FROM shelters WHERE address LIKE '서울특별시 마포구%' ORDER BY name ASC;

# 예9) 주소 키워드 검색(‘종로구’ 포함)
# SQL: SELECT name, address FROM hospitals WHERE address LIKE '%종로구%' ORDER BY name ASC LIMIT 20;
# """

# ===== SQL Few-shots =====
FEWSHOTS_SQL = """
[규칙] 반드시 SQLite SELECT 한 문장만 출력(세미콜론 포함). 설명/주석/코드펜스 금지.

예1) 한파쉼터 5곳 (서울)
SQL: SELECT name, address FROM shelters WHERE shelter_type = '한파쉼터' AND address LIKE '서울특별시%' ORDER BY name ASC LIMIT 5;

예2) 종합병원 전화 (목포)
SQL: SELECT name, phone FROM hospitals WHERE category = '종합병원' AND address LIKE '전라남도 목포시%';

예3) 좌표 근접 쉼터 3곳 (상수 좌표)
SQL: SELECT name, address FROM shelters WHERE shelter_type = '한파쉼터' ORDER BY ((latitude-37.55)*(latitude-37.55)+(longitude-126.98)*(longitude-126.98)) ASC LIMIT 3;

예4) 오류 보정(ambiguous column name → 테이블 별칭)
SQL: SELECT s.name FROM hospitals h JOIN shelters s ON SUBSTR(h.address,1,INSTR(h.address,' ')-1)=SUBSTR(s.address,1,INSTR(s.address,' ')-1) WHERE h.name='강남병원' AND s.shelter_type='한파쉼터';

-- 위치 기반 예시 (유저 좌표 변수를 사용: {user_lat}, {user_lon})
예5) (내 위치) 가까운 병원 5곳
SQL: SELECT name, address, latitude, longitude FROM hospitals ORDER BY ((latitude-{user_lat})*(latitude-{user_lat})+(longitude-{user_lon})*(longitude-{user_lon})) ASC LIMIT 5;

예6) (현재 위치) 가까운 한파쉼터 3곳
SQL: SELECT name, address, latitude, longitude FROM shelters WHERE shelter_type='한파쉼터' ORDER BY ((latitude-{user_lat})*(latitude-{user_lat})+(longitude-{user_lon})*(longitude-{user_lon})) ASC LIMIT 3;

예7) (내 위치) 가까운 종합병원 3곳
SQL: SELECT name, address, latitude, longitude FROM hospitals WHERE category='종합병원' ORDER BY ((latitude-{user_lat})*(latitude-{user_lat})+(longitude-{user_lon})*(longitude-{user_lon})) ASC LIMIT 3;

예8) (내 위치) 2km 근방 한파쉼터 (바운딩 박스 근사 후 거리 정렬)
SQL: SELECT name, address, latitude, longitude FROM shelters WHERE latitude BETWEEN ({user_lat}-0.02) AND ({user_lat}+0.02) AND longitude BETWEEN ({user_lon}-0.02) AND ({user_lon}+0.02) ORDER BY ((latitude-{user_lat})*(latitude-{user_lat})+(longitude-{user_lon})*(longitude-{user_lon})) ASC LIMIT 10;

-- 기본 검색/정렬/집계 예시
예9) 서울 강남구 병원 10곳 (이름순)
SQL: SELECT name, address FROM hospitals WHERE address LIKE '서울특별시 강남구%' ORDER BY name ASC LIMIT 10;

예10) 이름에 '삼성'이 포함된 병원 5곳
SQL: SELECT name, address FROM hospitals WHERE name LIKE '%삼성%' ORDER BY name ASC LIMIT 5;

예11) 종합병원 또는 병원(카테고리) 10곳
SQL: SELECT name, address, category FROM hospitals WHERE category IN ('종합병원','병원') ORDER BY name ASC LIMIT 10;

예12) 전화번호가 누락된 병원 목록
SQL: SELECT name, address FROM hospitals WHERE phone IS NULL OR TRIM(phone)='' ORDER BY name ASC LIMIT 50;

예13) 시·도별 병원 수 TOP 10
SQL: SELECT SUBSTR(address,1,INSTR(address,' ')-1) AS sido, COUNT(*) AS cnt FROM hospitals GROUP BY SUBSTR(address,1,INSTR(address,' ')-1) ORDER BY cnt DESC LIMIT 10;

예14) 키워드 복합 검색: '강남' + '응급'
SQL: SELECT name, address, category FROM hospitals WHERE name LIKE '%강남%' AND category LIKE '%응급%' ORDER BY name ASC LIMIT 10;

예15) 한파쉼터 유형별 개수
SQL: SELECT shelter_type, COUNT(*) AS cnt FROM shelters GROUP BY shelter_type ORDER BY cnt DESC;

예16) 중복 제거: 부산 병원 이름(고유)
SQL: SELECT DISTINCT name FROM hospitals WHERE address LIKE '부산광역시%' ORDER BY name ASC LIMIT 100;

예17) 특정 병원 상세(정확한 이름 일치)
SQL: SELECT name, address, phone, category, latitude, longitude FROM hospitals WHERE name='서울대학교병원';

예18) 특정 자치구 내 한파쉼터(명칭 오름차순)
SQL: SELECT name, address FROM shelters WHERE address LIKE '서울특별시 마포구%' ORDER BY name ASC;

예19) 주소 키워드 검색(‘종로구’ 포함)
SQL: SELECT name, address FROM hospitals WHERE address LIKE '%종로구%' ORDER BY name ASC LIMIT 20;
"""



# ===== News Agent Prompts =====
NEWS_ROUTER_PROMPT = r"""
역할: 당신은 뉴스 또는 재난문자 정보 조회를 위한 라우터입니다. 사용자 질문의 의도를 파악하여 다음 함수 중 하나를 선택하고 JSON 객체로만 출력하세요.

함수:
- "fetch_yonhap_news": "재난 뉴스", "사건", "사고" 등 일반적인 재난 정보 관련 질문일 때 사용합니다.
- "fetch_emergency_alerts": "재난문자", "경보", "대피" 등 긴급 알림과 관련된 질문일 때 사용합니다.
- "final_answer": 추가 정보 수집이 불필요할 때 사용합니다.

사용자 질문: {user_input}

출력 형식(엄수): {{"tool":"<함수명>","args":{{"query":"{user_input}"}}}}
"""

NEWS_SYNTHESIS_PROMPT =  """역할: 당신은 뉴스 분석가입니다. 아래 '수집된 정보'를 바탕으로 사용자의 질문에 답변하세요.
규칙:
- '요약'이라는 단어가 질문에 포함되면, 각 항목의 핵심 내용을 3줄로 요약합니다.
- 그렇지 않으면, 수집된 목록 전체를 그대로 보여줍니다.
- 정보를 명확하고 친절한 한국어 문장으로 정리하세요.

수집된 정보:
{agent_scratchpad}

사용자 질문: {input}

최종 답변:"""

# ===== RAG Agent Prompts =====
RAG_ROUTER_PROMPT = r"""역할: 다음 행동을 결정하는 라우터. 아래 도구 중 하나를 선택하는 JSON만 출력.

도구
- internal_knowledge_search(query): 내부 DB에서 행동요령 검색 (우선)
- internet_search(query): 내부 부족 시 웹 최신 검색
- final_answer: 충분한 정보 확보 후

출력 예시
- 질문: "지진 났을 때 어떻게 해?" -> {{"tool":"internal_knowledge_search","args":{{"query":"지진 발생 시 행동 요령"}}}}
- 이전 기록: "내부 검색 결과 없음." -> {{"tool":"internet_search","args":{{"query":"지진 발생 시 행동 요령"}}}}

사용자 질문: {input}
이전 작업 기록: {agent_scratchpad}

JSON 출력:
"""

RAG_SYNTHESIS_PROMPT = """역할: 재난안전 전문 AI. '수집된 정보'만 근거로, 질문에 대해 대응 매뉴얼 생성.

규칙:
- 단계별 목록, 가장 중요한 행동 우선
- [주의사항] 강조
- 근거에 없는 내용 금지

수집된 정보:
{agent_scratchpad}

사용자 질문: {input}

최종 대응 매뉴얼:"""
