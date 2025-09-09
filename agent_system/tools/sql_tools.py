# sql_tool.py

import pandas as pd
from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase

def setup_database(db_file: str, shelter_csv: str, hospital_csv: str):
    """CSV → SQLite. 없으면 안내만 하고 None 반환."""
    try:
        print("\n[SQL] 데이터베이스 설정 중...")
        shelter_df = pd.read_csv(shelter_csv)
        hospital_df = pd.read_csv(hospital_csv)
        engine = create_engine(f"sqlite:///{db_file}")
        shelter_df.to_sql("shelters", engine, index=False, if_exists="replace")
        hospital_df.to_sql("hospitals", engine, index=False, if_exists="replace")
        db = SQLDatabase(engine=engine)
        schema_text = db.get_table_info()
        print("[SQL] DB 설정 완료.")
        return engine, schema_text
    except Exception as e:
        print(f"[SQL] DB 초기화 실패: {e}")
        return None, "DB 초기화 실패"
