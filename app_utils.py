# app_utils.py
import streamlit as st
import requests
from datetime import datetime
from typing import Optional, List, Dict, Any

import pandas as pd  # (간단 가공용)
import config        # 안전데이터 포털 API 키 사용

# ------------------
# 내부 유틸
# ------------------
def _today_yyyymmdd() -> str:
    return datetime.now().strftime("%Y%m%d")

# ------------------
# 🔵 전역(세션) 위치 컨텍스트 저장/조회
# ------------------
def set_user_location(lat: float, lon: float, accuracy: Optional[float] = None) -> None:
    """
    Streamlit 세션 전역에 사용자 위치를 저장.
    예: {'lat': 37.5, 'lon': 127.0, 'accuracy': 12.3, 'ts': '...'}
    """
    st.session_state["user_location"] = {
        "lat": float(lat),
        "lon": float(lon),
        "accuracy": (float(accuracy) if accuracy is not None else None),
        "ts": datetime.now().isoformat(timespec="seconds")
    }

def get_user_location() -> Optional[Dict[str, Any]]:
    """세션 전역에 저장된 사용자 위치를 반환. 없으면 None."""
    return st.session_state.get("user_location")

_GEO_KEYWORDS = [
    "가까운", "근처", "주변", "근방", "인근", "부근",
    "병원", "응급실", "약국", "대피소", "shelter",
    "closest", "nearest", "nearby", "hospital", "pharmacy"
]

def _needs_geo_context(question: str) -> bool:
    q = (question or "").lower()
    return any(k in q for k in _GEO_KEYWORDS)

def _format_geo_for_prompt(loc: Dict[str, Any]) -> str:
    lat = loc.get("lat"); lon = loc.get("lon")
    acc = loc.get("accuracy")
    base = f"(사용자위치: lat={lat:.6f}, lon={lon:.6f})"
    return base if acc is None else f"{base}  정확도≈±{acc:.0f}m"

def maybe_attach_location_to_question(question: str) -> str:
    """
    질의가 위치 의존적일 때, 사용자 위치를 컨텍스트로 덧붙여 LLM이 SQL을 생성할 수 있게 함.
    Master/SQL Agent 코드를 수정하지 않고도 활용 가능.
    """
    loc = get_user_location()
    if not loc:
        return question
    if "lat=" in question and "lon=" in question:
        return question  # 이미 포함된 경우 중복 방지
    if _needs_geo_context(question):
        return f"{question}\n\n[컨텍스트] {_format_geo_for_prompt(loc)}"
    return question

# ------------------
# Open-Meteo 지오코딩 & 날씨
# ------------------
@st.cache_data(ttl=600)
def geocode_city(name: str) -> Optional[Dict[str, Any]]:
    """도시명을 위경도로 변환 (Open-Meteo Geocoding)."""
    try:
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": name, "count": 1, "language": "ko", "format": "json"},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        if not data.get("results"):
            return None
        res = data["results"][0]
        return {
            "name": res.get("name"),
            "country": res.get("country"),
            "lat": res.get("latitude"),
            "lon": res.get("longitude"),
        }
    except Exception:
        return None

@st.cache_data(ttl=300)
def fetch_weather(lat: float, lon: float) -> Optional[Dict[str, Any]]:
    """현재 날씨 (Open-Meteo Forecast)."""
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current_weather": True,
                "hourly": "temperature_2m,precipitation,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=10,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None

# ------------------
# 오늘 재난 뉴스 (제목만)
# ------------------
@st.cache_data(ttl=180)
def fetch_disaster_news_titles(limit: int = 5) -> List[str]:
    """
    안전데이터 포털 연합뉴스 API (DSSP-IF-00051).
    오늘자 재난 관련 뉴스 제목만 상위 N개 반환.
    """
    url = "https://www.safetydata.go.kr/V2/api/DSSP-IF-00051"
    payloads = {
        "serviceKey": config.YONHAP_NEWS_API_KEY,
        "returnType": "json",
        "pageNo": 1,
        "numOfRows": max(1, min(limit, 20)),
        "inqDt": _today_yyyymmdd(),
    }
    try:
        resp = requests.get(url, params=payloads, verify=False, timeout=10)
        resp.raise_for_status()
        data = resp.json().get("body", [])
        if not data:
            return []
        # 제목 컬럼만 안전 추출
        titles = []
        for item in data[:limit]:
            ttl = (item.get("YNA_TTL") or "").strip()
            if ttl:
                titles.append(ttl)
        return titles
    except Exception:
        return []

# ------------------
# 오늘 긴급재난문자 (최신 1건)
# ------------------
@st.cache_data(ttl=180)
def fetch_emergency_alert_top1() -> Optional[Dict[str, str]]:
    """
    안전데이터 포털 긴급재난문자 API (DSSP-IF-00247).
    오늘자 데이터 중 최신 1건만 반환.
    반환 예: {"time": "...", "region": "...", "content": "..."}
    """
    url = "https://www.safetydata.go.kr/V2/api/DSSP-IF-00247"
    payloads = {
        "serviceKey": config.EMERGENCY_MESSAGE_API_KEY,
        "returnType": "json",
        "pageNo": 1,
        "numOfRows": 1,  # 상위 1건만
        "crtDt": _today_yyyymmdd(),
    }
    try:
        resp = requests.get(url, params=payloads, verify=False, timeout=10)
        resp.raise_for_status()
        data = resp.json().get("body", [])
        if not data:
            return None
        item = data[0]
        return {
            "time": (item.get("CRT_DT") or "").strip(),
            "region": (item.get("RCPTN_RGN_NM") or "").strip(),
            "content": (item.get("MSG_CN") or "").strip(),
        }
    except Exception:
        return None

# app_utils.py 맨 아래 __all__ 위나, 적절한 위치에 추가
def get_user_coords():
    """
    세션 전역 위치에서 (lat, lon) 튜플을 반환.
    없으면 (None, None).
    """
    loc = get_user_location()
    if not loc or "lat" not in loc or "lon" not in loc:
        return (None, None)
    try:
        return (float(loc["lat"]), float(loc["lon"]))
    except Exception:
        return (None, None)
        
__all__ = [
    # 위치 컨텍스트
    "set_user_location",
    "get_user_location",
    "maybe_attach_location_to_question",
    # 지오코딩/날씨/뉴스/문자
    "geocode_city",
    "fetch_weather",
    "fetch_disaster_news_titles",
    "fetch_emergency_alert_top1",
]
