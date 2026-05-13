#--- BP 参数优化完成 ---
#核心拟合区间: [-3.0, 3.0]
#最佳系数 Beta: [0.0538 0.     0.     0.     0.     0.254  0.7839 0.8939]
#
#--- FP16 Piecewise + Poly 拟合 评估报告 ---
#MAE:  0.014583
#RMSE: 0.017977
#Avg Relative Error / MRED: 15.6273%
#
#--- 64-bit SC 硬件模拟 (Piecewise) 评估报告 ---
#MAE:  0.021212
#RMSE: 0.025909
#Avg Relative Error / MRED: 21.8162%

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import minimize
from scipy.special import comb
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# 1. 抓取数据 (与之前相同)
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
inputs = tokenizer("Optimizing Stochastic Computing for MRED.", return_tensors="pt").to("cuda:0")
with torch.no_grad():
    model(**inputs)
handle.remove()

x_raw = captured_x[0].numpy()

# ==========================================
# 2. 硬件级分段 (Piecewise) 设置
# ==========================================
# 我们只针对 [-3, 3] 训练多项式
X_MIN, X_MAX = -3.0, 3.0
# SiLU 在 [-3, 3] 的极值大概在 -0.278 到 3.01 之间
Y_MIN, Y_MAX = -0.3, 3.1 

DEGREE = 7
SC_SEQ_LEN = 64

def map_x_to_t(x_val): return (x_val - X_MIN) / (X_MAX - X_MIN)
def map_g_to_y(g_val): return g_val * (Y_MAX - Y_MIN) + Y_MIN

# ==========================================
# 3. 针对 MRED 优化的 BP 拟合
# ==========================================
x_train = np.linspace(X_MIN, X_MAX, 500)
t_train = map_x_to_t(x_train)
y_train_true = x_train * (1 / (1 + np.exp(-x_train)))
g_train_target = (y_train_true - Y_MIN) / (Y_MAX - Y_MIN)

def bernstein_poly(t, betas):
    N = len(betas) - 1
    res = np.zeros_like(t)
    for k in range(N + 1):
        res += betas[k] * comb(N, k) * (t**k) * ((1 - t)**(N - k))
    return res

# 核心：修改损失函数，强化对 MRED 的敏感度
def custom_loss(betas):
    g_pred = bernstein_poly(t_train, betas)
    y_pred = map_g_to_y(g_pred)
    
    mse = np.mean((y_pred - y_train_true)**2)
    # 计算相对误差 (避开极零点)
    valid = np.abs(y_train_true) > 0.05
    mred = np.mean(np.abs(y_pred[valid] - y_train_true[valid]) / np.abs(y_train_true[valid]))
    
    # 权重：让优化器同时压低绝对误差和相对误差
    return mse + mred * 0.1 

bounds = [(0.0, 1.0) for _ in range(DEGREE + 1)]
init_betas = np.ones(DEGREE + 1) * 0.5
res = minimize(custom_loss, init_betas, bounds=bounds, method='L-BFGS-B')
betas = res.x

print("\n--- BP 参数优化完成 ---")
print(f"核心拟合区间: [{X_MIN}, {X_MAX}]")
print(f"最佳系数 Beta: {np.round(betas, 4)}")

# ==========================================
# 4. 全数据验证 (模拟实际推理硬件行为)
# ==========================================
# 过滤掉真实的极零点（行业规矩，防止 0.0001 级别的真值导致除以 0）
valid_idx = np.abs(x_raw * (1 / (1 + np.exp(-x_raw)))) > 0.05
x_eval = x_raw[valid_idx]
y_true = x_eval * (1 / (1 + np.exp(-x_eval)))

# 硬件模拟器 (分段执行)
def hardware_sc_simulator(x_in, betas_quant):
    y_out = np.zeros_like(x_in)
    
    # 区域 1: x < -3 -> 输出 0
    mask1 = x_in < X_MIN
    y_out[mask1] = 0.0
    
    # 区域 2: x > 3 -> 线性输出 (可以视为直接通过，或另一组极简多项式)
    # 为测试非线性拟合本身，对于超出的正数我们也采用近似 y ≈ x
    mask2 = x_in > X_MAX
    y_out[mask2] = x_in[mask2]
    
    # 区域 3: [-3, 3] 区间进行 64-bit SC 拟合
    mask3 = (~mask1) & (~mask2)
    t_in = map_x_to_t(x_in[mask3])
    
    # 模拟 SC 64位量化
    t_quant = np.round(t_in * SC_SEQ_LEN) / SC_SEQ_LEN
    g_raw = bernstein_poly(t_quant, betas_quant)
    g_quant = np.round(g_raw * SC_SEQ_LEN) / SC_SEQ_LEN
    
    y_out[mask3] = map_g_to_y(g_quant)
    return y_out

# 测试纯 FP16 BP (无 SC 量化)
def fp_poly_simulator(x_in, betas_fp):
    y_out = np.zeros_like(x_in)
    mask1 = x_in < X_MIN
    y_out[mask1] = 0.0
    mask2 = x_in > X_MAX
    y_out[mask2] = x_in[mask2]
    
    mask3 = (~mask1) & (~mask2)
    t_in = map_x_to_t(x_in[mask3])
    g_raw = bernstein_poly(t_in, betas_fp)
    y_out[mask3] = map_g_to_y(g_raw)
    return y_out

y_poly_fp16 = fp_poly_simulator(x_eval, betas)

betas_sc = np.round(betas * SC_SEQ_LEN) / SC_SEQ_LEN
y_sc_64 = hardware_sc_simulator(x_eval, betas_sc)

# ==========================================
# 5. 计算指标
# ==========================================
def print_metrics(y_t, y_p, name):
    mae = np.mean(np.abs(y_p - y_t))
    rmse = np.sqrt(np.mean((y_p - y_t)**2))
    rel_err = np.abs(y_p - y_t) / np.abs(y_t)
    mred = np.mean(rel_err)
    
    print(f"\n--- {name} 评估报告 ---")
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Avg Relative Error / MRED: {mred:.4%}")

print_metrics(y_true, y_poly_fp16, "FP16 Piecewise + Poly 拟合")
print_metrics(y_true, y_sc_64, "64-bit SC 硬件模拟 (Piecewise)")