# config.py
import os
from dotenv import load_dotenv

load_dotenv()

# --- 모델 설정 ---
HF_MODEL_ID = "K-intelligence/Midm-2.0-Base-Instruct"

# --- API 키 설정 (환경 변수 권장) ---
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
YONHAP_NEWS_API_KEY = os.environ.get("YONHAP_NEWS_API_KEY")
EMERGENCY_MESSAGE_API_KEY = os.environ.get("EMERGENCY_MESSAGE_API_KEY")

# --- 파일 경로 ---
DATA_DIR = "./data"
ACTION_GUIDELINES_CSV = os.path.join(DATA_DIR, "ActionGuidelines.csv")
EMERGENCY_SHELTER_CSV = os.path.join(DATA_DIR, "Emergency_Shelter.csv")
HOSPITAL_DIRECTORY_CSV = os.path.join(DATA_DIR, "Hospital_Directory.csv")
DB_FILE = "shelters_and_hospitals.db"

# --- 웹 검색 도메인 설정 ---
TAVILY_DAYS_DEFAULT = 30
KR_GOV_DOMAINS = [
    "safekorea.go.kr", "mois.go.kr", "kma.go.kr", "forest.go.kr", "kfs.go.kr",
    "korea.kr", "119.go.kr", "gg.go.kr", "gapyeong.go.kr", "seoul.go.kr",
    "busan.go.kr", "daegu.go.kr", "ulsan.go.kr", "gyeonggi.go.kr", "jeju.go.kr",
]
GLOBAL_EXCLUDES = [
    "reuters.com", "latimes.com", "cnn.com", "newsweek.com", "x.com",
    "twitter.com", "facebook.com", "instagram.com", "reddit.com", "medium.com"
]
