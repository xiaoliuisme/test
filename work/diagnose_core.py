import torch
import numpy as np
from lifelong_model import DiagnosisNet, WEIGHT_FUSION, DEVICE, load_scaler, FEATURE_COLS
import os


def predict_disease(age, bp, glucose, cholesterol):
    # 检查模型文件是否存在
    if not os.path.exists(WEIGHT_FUSION):
        return {
            "normal_prob": 0.5,
            "ill_prob": 0.5,
            "result": "模型未训练，请先完成训练步骤",
        }

    model = DiagnosisNet().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHT_FUSION, map_location=DEVICE))
    model.eval()

    # 构造输入并做标准化
    input_np = np.array([[age, bp, glucose, cholesterol]], dtype=np.float32)
    scaler = load_scaler()
    if scaler is not None:
        input_np = scaler.transform(input_np)

    input_x = torch.tensor(input_np, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        out = model(input_x)
        prob = torch.softmax(out, dim=1)[0]
        normal_prob = float(prob[0])
        ill_prob = float(prob[1])
    return {
        "normal_prob": round(normal_prob, 4),
        "ill_prob": round(ill_prob, 4),
        "result": "患病高风险" if ill_prob > 0.5 else "健康低风险",
    }