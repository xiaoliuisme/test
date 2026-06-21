import pandas as pd
import os
from database import insert_raw_patient

UPLOAD_DIR = "static/upload"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 手动单条录入
def add_single_patient(age, bp, glucose, cholesterol, disease_label):
    pid = insert_raw_patient(age, bp, glucose, cholesterol, disease_label)
    return {"status": "success", "patient_id": pid}

# CSV批量上传解析入库
def batch_upload_csv(file_path):
    df = pd.read_csv(file_path)
    count = 0
    for _, row in df.iterrows():
        try:
            insert_raw_patient(
                int(row["age"]),
                int(row["bp"]),
                float(row["glucose"]),
                int(row["cholesterol"]),
                int(row["disease_label"])
            )
            count += 1
        except Exception as e:
            continue
    return {"import_count": count}