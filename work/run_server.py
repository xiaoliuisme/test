from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import os
import shutil
import torch
from lifelong_model import DiagnosisNet, DEVICE

from database import get_all_raw_data, get_all_clean_data
from data_collect import add_single_patient, batch_upload_csv, UPLOAD_DIR
from data_filter import run_filter_pipeline
from lifelong_model import train_old_model, train_fusion_model, eval_model
from diagnose_core import predict_disease

app = FastAPI(title="终生学习医疗辅助诊断系统")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# 首页
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")

# 数据收集页面
@app.get("/collect", response_class=HTMLResponse)
async def page_collect(request: Request):
    df = get_all_raw_data()
    return templates.TemplateResponse(request, "collect.html", {
        "data": df.to_dict("records")
    })

# 数据筛选页面
@app.get("/filter", response_class=HTMLResponse)
async def page_filter(request: Request):
    raw_df = get_all_raw_data()
    clean_df = get_all_clean_data()
    return templates.TemplateResponse(request, "filter.html", {
        "raw": raw_df.to_dict("records"),
        "clean": clean_df.to_dict("records")
    })

# 训练页面
@app.get("/train_fusion", response_class=HTMLResponse)
async def page_train(request: Request):
    df = get_all_clean_data()
    return templates.TemplateResponse(request, "train_fusion.html", {
        "data": df.to_dict("records")
    })

# 诊断页面
@app.get("/diagnose", response_class=HTMLResponse)
async def page_diagnose(request: Request):
    return templates.TemplateResponse(request, "diagnose.html")

# 模型对比页面
@app.get("/compare", response_class=HTMLResponse)
async def page_compare(request: Request):
    return templates.TemplateResponse(request, "compare.html")

# API：执行数据筛选清洗
@app.post("/api/run_filter")
async def api_filter():
    raw_df = get_all_raw_data()
    clean_df = run_filter_pipeline(raw_df)
    return {"raw_count": len(raw_df), "clean_count": len(clean_df)}

# API：训练旧模型
@app.post("/api/train_old")
async def api_train_old():
    df_all = get_all_clean_data()
    df_old = df_all[df_all["disease_label"]==0].copy()
    train_old_model(df_old)
    # 修复模型加载逻辑
    model_old = DiagnosisNet().to(DEVICE)
    model_old.load_state_dict(torch.load("weights/old_model/model.pth", map_location=DEVICE))
    acc = eval_model(model_old, df_old)
    return {"acc_old_task": acc}

# API：EWC新旧知识融合训练
@app.post("/api/train_fusion")
async def api_fusion(lam:int=Form(1500)):
    df_all = get_all_clean_data()
    df_old = df_all[df_all["disease_label"]==0]
    df_new = df_all[df_all["disease_label"]==1]
    train_fusion_model(df_old, df_new, ewc_lambda=lam)
    # 修复融合模型加载逻辑
    model_fusion = DiagnosisNet().to(DEVICE)
    model_fusion.load_state_dict(torch.load("weights/fusion_model/model.pth", map_location=DEVICE))
    acc_old = eval_model(model_fusion, df_old)
    acc_new = eval_model(model_fusion, df_new)
    return {"acc_old":acc_old, "acc_new":acc_new}

# API：诊断预测
@app.post("/api/predict")
async def api_pred(age:int=Form(),bp:int=Form(),glucose:float=Form(),cholesterol:int=Form()):
    return predict_disease(age,bp,glucose,cholesterol)

# 文件上传接口（数据收集页CSV上传）
@app.post("/api/upload_csv")
async def upload_csv(file: UploadFile):
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"msg":"上传成功", "path":save_path}

# 新增单条病历接口
@app.post("/api/add_patient")
async def add_patient(
    age:int=Form(),
    bp:int=Form(),
    glucose:float=Form(),
    cholesterol:int=Form(),
    disease_label:int=Form()
):
    add_single_patient(age,bp,glucose,cholesterol,disease_label)
    return {"msg":"数据录入完成"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("run_server:app", host="127.0.0.1", port=8000, reload=True)