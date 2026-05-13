#--- 双区 BP 参数 ---
#负区 [-3, 0] Beta: [0.481  0.6059 1.     1.     1.     0.    ]
#正区 [0, 3] Beta: [0.     0.0999 0.2761 0.5217 0.7303 0.9539]
#
#============================================================
#双区硬件模拟精度对比 (MRED 目标 < 4%)
#============================================================
#FP16 (理论极值)            | MAE: 0.0015 | RMSE: 0.0027 | MRED: 1.39%
#64-bit SC              | MAE: 0.0097 | RMSE: 0.0124 | MRED: 10.72%
#128-bit SC             | MAE: 0.0054 | RMSE: 0.0066 | MRED: 5.63%
#256-bit SC             | MAE: 0.0034 | RMSE: 0.0042 | MRED: 3.40%

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import minimize
from scipy.special import comb
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# 1. 抓取真实数据 (复用之前逻辑)
# ==========================================
model_path = "/home/junyang/file/myscripts/llama_3.2"
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype=torch.float16, device_map={"": "cuda:0"}, low_cpu_mem_usage=True
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

captured_x = []
def hook_fn(module, input, output):
    captured_x.append(input[0].detach().cpu().float().flatten())

handle = model.model.layers[0].mlp.gate_proj.register_forward_hook(hook_fn)
inputs = tokenizer("Pushing the physical limits of 64-bit stochastic computing.", return_tensors="pt").to("cuda:0")
with torch.no_grad():
    model(**inputs)
handle.remove()

x_raw = captured_x[0].numpy()
valid_idx = np.abs(x_raw * (1 / (1 + np.exp(-x_raw)))) > 0.05
x_eval = x_raw[valid_idx]
y_true = x_eval * (1 / (1 + np.exp(-x_eval)))

# ==========================================
# 2. 双区 (Dual-Region) BP 训练设置
# ==========================================
DEGREE = 5 # 分区后非线性降低，5阶足矣，节省硬件乘法器

# 区域 N (负半轴): [-3, 0] -> Y 范围大约 [-0.3, 0]
def train_region_negative():
    x_train = np.linspace(-3.0, 0.0, 300)
    y_train = x_train * (1 / (1 + np.exp(-x_train)))
    
    # 将 X [-3, 0] 映射到 t [0, 1]
    t_train = (x_train + 3.0) / 3.0
    # 将 Y [-0.3, 0] 映射到 g [0, 1] (注意翻转符号以保持系数为正)
    g_target = -y_train / 0.3
    
    def loss_fn(betas):
        g_pred = sum([betas[k] * comb(DEGREE, k) * (t_train**k) * ((1 - t_train)**(DEGREE - k)) for k in range(DEGREE + 1)])
        y_pred = -g_pred * 0.3
        mred = np.mean(np.abs(y_pred - y_train) / (np.abs(y_train) + 1e-5))
        return np.mean((y_pred - y_train)**2) + mred * 0.5

    res = minimize(loss_fn, np.ones(DEGREE + 1)*0.5, bounds=[(0,1)]*(DEGREE+1), method='L-BFGS-B')
    return res.x

# 区域 P (正半轴): [0, 3] -> Y 范围大约 [0, 3.0]
def train_region_positive():
    x_train = np.linspace(0.0, 3.0, 300)
    y_train = x_train * (1 / (1 + np.exp(-x_train)))
    
    t_train = x_train / 3.0
    g_target = y_train / 3.0
    
    def loss_fn(betas):
        g_pred = sum([betas[k] * comb(DEGREE, k) * (t_train**k) * ((1 - t_train)**(DEGREE - k)) for k in range(DEGREE + 1)])
        y_pred = g_pred * 3.0
        mred = np.mean(np.abs(y_pred - y_train) / (np.abs(y_train) + 1e-5))
        return np.mean((y_pred - y_train)**2) + mred * 0.5

    res = minimize(loss_fn, np.ones(DEGREE + 1)*0.5, bounds=[(0,1)]*(DEGREE+1), method='L-BFGS-B')
    return res.x

betas_neg = train_region_negative()
betas_pos = train_region_positive()

print("\n--- 双区 BP 参数 ---")
print(f"负区 [-3, 0] Beta: {np.round(betas_neg, 4)}")
print(f"正区 [0, 3] Beta: {np.round(betas_pos, 4)}")

# ==========================================
# 3. 硬件模拟与评测
# ==========================================
def simulate_hardware(x_in, seq_len):
    y_out = np.zeros_like(x_in)
    
    # 截断处理
    mask_lt = x_in < -3.0
    mask_gt = x_in > 3.0
    y_out[mask_lt] = 0.0
    y_out[mask_gt] = x_in[mask_gt]
    
    # 负区处理
    mask_neg = (x_in >= -3.0) & (x_in < 0.0)
    if mask_neg.any():
        t_in = (x_in[mask_neg] + 3.0) / 3.0
        t_quant = np.round(t_in * seq_len) / seq_len
        b_quant = np.round(betas_neg * seq_len) / seq_len
        g_raw = sum([b_quant[k] * comb(DEGREE, k) * (t_quant**k) * ((1 - t_quant)**(DEGREE - k)) for k in range(DEGREE + 1)])
        g_quant = np.round(g_raw * seq_len) / seq_len
        y_out[mask_neg] = -g_quant * 0.3
        
    # 正区处理
    mask_pos = (x_in >= 0.0) & (x_in <= 3.0)
    if mask_pos.any():
        t_in = x_in[mask_pos] / 3.0
        t_quant = np.round(t_in * seq_len) / seq_len
        b_quant = np.round(betas_pos * seq_len) / seq_len
        g_raw = sum([b_quant[k] * comb(DEGREE, k) * (t_quant**k) * ((1 - t_quant)**(DEGREE - k)) for k in range(DEGREE + 1)])
        g_quant = np.round(g_raw * seq_len) / seq_len
        y_out[mask_pos] = g_quant * 3.0
        
    return y_out

def print_metrics(y_p, name):
    mae = np.mean(np.abs(y_p - y_true))
    rmse = np.sqrt(np.mean((y_p - y_true)**2))
    mred = np.mean(np.abs(y_p - y_true) / np.abs(y_true))
    print(f"{name:<22} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | MRED: {mred:.2%}")

print("\n" + "="*60)
print("双区硬件模拟精度对比 (MRED 目标 < 4%)")
print("="*60)
# FP16 (无限序列长度)
print_metrics(simulate_hardware(x_eval, 9999999), "FP16 (理论极值)")
# 探索硬件位宽
print_metrics(simulate_hardware(x_eval, 64),  "64-bit SC")
print_metrics(simulate_hardware(x_eval, 128), "128-bit SC")
print_metrics(simulate_hardware(x_eval, 256), "256-bit SC")
print("="*60)