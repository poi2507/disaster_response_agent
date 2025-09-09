#news_tools.py

import requests
import pandas as pd
from datetime import datetime
from langchain.tools import tool
import config

def _today_yyyymmdd():
    return datetime.now().date().strftime("%Y%m%d")

def build_news_tools():
    @tool
    def fetch_yonhap_news(query: str) -> str:
        """연합뉴스 API를 통해 최신 재난 관련 뉴스를 검색합니다."""
        print(f"\n> 도구 실행: fetch_yonhap_news(query='{query}')")
        url = "https://www.safetydata.go.kr/V2/api/DSSP-IF-00051"
        payloads = {
            "serviceKey": config.YONHAP_NEWS_API_KEY,
            "returnType": "json", "pageNo": 1, "numOfRows": 5,
            "inqDt": _today_yyyymmdd(),
        }
        try:
            resp = requests.get(url, params=payloads, verify=False)
            resp.raise_for_status()
            data = resp.json().get("body", [])
            if not data:
                return "(조회된 뉴스 없음)"
            df = pd.DataFrame(data)
            df = df[['YNA_TTL', 'YNA_CN']].rename(columns={'YNA_TTL':'title', 'YNA_CN':'content'})
            return f"'{query}'에 대한 최신 뉴스 검색 결과:\n{df.to_string(index=False)}"
        except Exception as e:
            return f"뉴스 API 조회 실패: {e}"

    @tool
    def fetch_emergency_alerts(query: str) -> str:
        """긴급재난문자 API를 통해 최신 재난문자 정보를 검색합니다."""
        print(f"\n> 도구 실행: fetch_emergency_alerts(query='{query}')")
        url = "https://www.safetydata.go.kr/V2/api/DSSP-IF-00247"
        payloads = {
            "serviceKey": config.EMERGENCY_MESSAGE_API_KEY,
            "returnType": "json", "pageNo": 1, "numOfRows": 5,
            "crtDt": _today_yyyymmdd(),
        }
        try:
            resp = requests.get(url, params=payloads, verify=False)
            resp.raise_for_status()
            data = resp.json().get("body", [])
            if not data:
                return "(조회된 재난문자 없음)"

            filtered = [{
                'time': item.get('CRT_DT'),
                'region': item.get('RCPTN_RGN_NM'),
                'content': item.get('MSG_CN'),
            } for item in data]
            df = pd.DataFrame(filtered)
            return f"'{query}'에 대한 최신 재난문자 검색 결과:\n{df.to_string(index=False)}"
        except Exception as e:
            return f"재난문자 API 조회 실패: {e}"

    return [fetch_yonhap_news, fetch_emergency_alerts]
