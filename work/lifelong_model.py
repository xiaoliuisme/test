import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHT_OLD = "weights/old_model/model.pth"
WEIGHT_FUSION = "weights/fusion_model/model.pth"
WEIGHT_SCALER = "weights/scaler.pkl"
os.makedirs("weights/old_model", exist_ok=True)
os.makedirs("weights/fusion_model", exist_ok=True)

FEATURE_COLS = ["age", "bp", "glucose", "cholesterol"]


# 基础诊断网络（小而精，避免过拟合导致Fisher=0）
class DiagnosisNet(nn.Module):
    def __init__(self, input_dim=4, num_class=2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, num_class),
        )

    def forward(self, x):
        return self.layers(x)


# EWC 工具类
class EWC:
    def __init__(self, model, old_loader):
        self.model = model
        # 冻结旧参数副本
        self.old_params = {
            n: p.clone().detach()
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        self.fisher = {
            n: torch.zeros_like(p).to(DEVICE)
            for n, p in self.old_params.items()
        }
        self._calc_fisher_matrix(old_loader)

    def _calc_fisher_matrix(self, loader):
        """计算Fisher信息矩阵的对角线近似"""
        criterion = nn.CrossEntropyLoss()
        n_batches = len(loader)
        for data, label in loader:
            data, label = data.to(DEVICE), label.to(DEVICE)
            self.model.zero_grad()
            out = self.model(data)
            loss = criterion(out, label)
            loss.backward()
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += param.grad**2 / n_batches

    def get_ewc_loss(self, lam=100, eps=1e-4):
        """
        EWC正则损失 = lam * Σ (fisher_i + eps) * (θ_i - θ_i_old)^2
        eps: 基线重要性，防止Fisher=0时约束完全失效
        """
        loss_sum = 0.0
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.old_params:
                importance = self.fisher[name] + eps
                loss_sum += torch.sum(
                    importance * (param - self.old_params[name]) ** 2
                )
        return lam * loss_sum


def fit_scaler(df):
    """在训练数据上拟合标准化器并保存"""
    import pickle
    scaler = StandardScaler()
    scaler.fit(df[FEATURE_COLS].values)
    with open(WEIGHT_SCALER, "wb") as f:
        pickle.dump(scaler, f)
    return scaler


def load_scaler():
    """加载已保存的标准化器"""
    import pickle
    if os.path.exists(WEIGHT_SCALER):
        with open(WEIGHT_SCALER, "rb") as f:
            return pickle.load(f)
    return None


def df_to_loader(df, batch_size=16):
    """DataFrame → 标准化后的 DataLoader"""
    x = torch.tensor(df[FEATURE_COLS].values, dtype=torch.float32)
    y = torch.tensor(df["disease_label"].values, dtype=torch.long)
    # 如果 scaler 存在，对特征做标准化
    scaler = load_scaler()
    if scaler is not None:
        x_np = scaler.transform(x.numpy())
        x = torch.tensor(x_np, dtype=torch.float32)
    dataset = torch.utils.data.TensorDataset(x, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return loader


# 1. 训练旧任务基础模型
def train_old_model(df_old, epoch=15, lr=1e-3):
    # 先拟合 scaler
    fit_scaler(df_old)
    loader = df_to_loader(df_old)
    model = DiagnosisNet().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    cri = nn.CrossEntropyLoss()
    for e in range(epoch):
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            pred = model(x)
            loss = cri(pred, y)
            loss.backward()
            opt.step()
            total_loss += loss.item()
    torch.save(model.state_dict(), WEIGHT_OLD)
    return model


# 2. EWC增量训练，融合新旧知识
def train_fusion_model(df_old, df_new, ewc_lambda=1500, epoch=30, lr=1e-3):
    # 确保 scaler 已拟合
    if load_scaler() is None:
        fit_scaler(df_old)

    old_loader = df_to_loader(df_old)
    new_loader = df_to_loader(df_new)

    model = DiagnosisNet().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHT_OLD, map_location=DEVICE))

    # 构建 EWC（在旧数据上计算Fisher重要性矩阵）
    ewc = EWC(model, old_loader)

    opt = optim.Adam(model.parameters(), lr=lr)
    cri = nn.CrossEntropyLoss()

    for e in range(epoch):
        total_loss = 0.0
        for x, y in new_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            pred = model(x)
            loss_cls = cri(pred, y)
            loss_ewc = ewc.get_ewc_loss(ewc_lambda)
            total = loss_cls + loss_ewc
            total.backward()
            opt.step()
            total_loss += total.item()

    torch.save(model.state_dict(), WEIGHT_FUSION)
    return model


# 模型准确率评估
def eval_model(model, df):
    loader = df_to_loader(df)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            pred_idx = torch.argmax(pred, dim=1)
            correct += (pred_idx == y).sum().item()
            total += y.shape[0]
    acc = correct / total if total > 0 else 0.0
    return round(acc, 4)