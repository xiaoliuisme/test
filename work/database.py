import sqlite3
import pandas as pd
import os

DB_PATH = "db.sqlite3"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # 原始病历数据表
    cur.execute('''
    CREATE TABLE IF NOT EXISTS patient_raw (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        age INTEGER,
        bp INTEGER,
        glucose REAL,
        cholesterol INTEGER,
        disease_label INTEGER,
        create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    # 清洗后数据集表
    cur.execute('''
    CREATE TABLE IF NOT EXISTS patient_clean (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        age INTEGER,
        bp INTEGER,
        glucose REAL,
        cholesterol INTEGER,
        disease_label INTEGER,
        source_raw_id INTEGER
    )
    ''')
    conn.commit()
    conn.close()

# 插入单条采集数据
def insert_raw_patient(age, bp, glucose, cholesterol, label):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO patient_raw (age,bp,glucose,cholesterol,disease_label) VALUES (?,?,?,?,?)",
        (age, bp, glucose, cholesterol, label)
    )
    conn.commit()
    last_id = cur.lastrowid
    conn.close()
    return last_id

# 查询全部原始数据
def get_all_raw_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM patient_raw", conn)
    conn.close()
    return df

# 批量写入清洗后数据
def save_clean_data(df_clean):
    conn = sqlite3.connect(DB_PATH)
    df_clean.to_sql("patient_clean", conn, if_exists="append", index=False)
    conn.close()

def get_all_clean_data():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM patient_clean", conn)
    conn.close()
    return df

# 初始化数据库
init_db()