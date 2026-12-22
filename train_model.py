# -*- coding: utf-8 -*-
"""Script huấn luyện và đánh giá mô hình FPT-VoC AI."""
import os
import json
import pandas as pd
from generate_data import generate_dataset
from sentiment_engine import train_voc_models

DATA_PATH = os.path.join("data", "fptshop_feedback_1500.csv")
MODEL_PATH = os.path.join("models", "voc_models.joblib")

def main():
    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        df = generate_dataset(1500, seed=42)
        df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    else:
        df = pd.read_csv(DATA_PATH)

    bundle = train_voc_models(df, model_path=MODEL_PATH)
    print("=== KẾT QUẢ HUẤN LUYỆN MÔ HÌNH FPT-VoC AI ===")
    print(f"Tập huấn luyện: {bundle['n_train']} mẫu | Tập kiểm thử: {bundle['n_test']} mẫu")
    sm = bundle["sentiment_metrics"]
    tm = bundle["topic_metrics"]
    print(f"[Phân loại Cảm xúc] Accuracy: {sm['accuracy']*100:.2f}% | Macro-F1: {sm['macro_f1']*100:.2f}%")
    print(f"[Phân loại Chủ đề ] Accuracy: {tm['accuracy']*100:.2f}% | Macro-F1: {tm['macro_f1']*100:.2f}%")

if __name__ == "__main__":
    main()
