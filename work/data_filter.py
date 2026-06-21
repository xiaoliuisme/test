import pandas as pd
import numpy as np
from database import save_clean_data

def filter_dataset(df, min_valid_ratio=0.7, std_threshold=3):
    df_copy = df.copy()
    # 1. 删除缺失过多样本
    valid_rate = df_copy.count(axis=1) / df_copy.shape[1]
    df_copy = df_copy[valid_rate >= min_valid_ratio]
    # 2. 去重
    df_copy = df_copy.drop_duplicates()
    # 3. 3σ剔除离群值
    num_cols = ["age", "bp", "glucose", "cholesterol"]
    for col in num_cols:
        if col not in df_copy.columns:
            continue
        mean = df_copy[col].mean()
        std = df_copy[col].std()
        df_copy = df_copy[(df_copy[col] >= mean - std_threshold * std) &
                          (df_copy[col] <= mean + std_threshold * std)]
    return df_copy

def run_filter_pipeline(raw_df):
    clean_df = filter_dataset(raw_df)
    # 映射列到 patient_clean 表结构：id -> source_raw_id，去掉 create_time
    if "id" in clean_df.columns:
        clean_df = clean_df.rename(columns={"id": "source_raw_id"})
    clean_df = clean_df.drop(columns=["create_time"], errors="ignore")
    save_clean_data(clean_df)
    return clean_df