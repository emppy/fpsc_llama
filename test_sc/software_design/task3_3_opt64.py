import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import minimize
from scipy.special import comb
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
warnings.filterwarnings('ignore')

model_path = "/home/junyang/file/myscripts/llama_3.2"

print("="*70)
print("1. 加载模型与抓取全层评估数据...")
print("="*70)
model = AutoModelForCausalLM.from_pretrained(
    model_path, dtype=torch.float16, device_map={"": "cuda:0"}, low_cpu_mem_usage=True
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 用于存储所有层的数据
layer_data = {}
num_layers = len(model.model.layers)

def get_hook(layer_idx):
    def hook_fn(module, input, output):
        # 取扁平化后的 float numpy 数据
        layer_data[layer_idx] = input[0].detach().cpu().float().flatten().numpy()
    return hook_fn

# 给所有层注册 Hook
handles = []
for i in range(num_layers):
    h = model.model.layers[i].mlp.gate_proj.register_forward_hook(get_hook(i))
    handles.append(h)

prompt = "Evaluating the robustness of Tri-Region Stochastic Computing architecture across all transformer layers."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

with torch.no_grad():
    model(**inputs)

for h in handles:
    h.remove()

print(f"数据抓取完成，共捕获 {num_layers} 层激活数据。\n")

print("="*70)
print(f"{'Layer':<6} | {'有效数据量':<10} | {'FP16 MRED':<12} | {'64-bit MRED (三区极限)'}")
print("-" * 70)

# ==========================================
# 2. 核心优化函数封装
# ==========================================
DEGREE = 5
SEQ_LEN = 64

def optimize_layer(x_raw):
    # 过滤极零点
    valid_idx = np.abs(x_raw * (1 / (1 + np.exp(-x_raw)))) > 0.05
    x_eval = x_raw[valid_idx]
    y_true = x_eval * (1 / (1 + np.exp(-x_eval)))
    
    if len(x_eval) == 0:
        return 0.0, 0.0, 0
        
    # --- 阶段 A: 三区 FP16 拟合 ---
    def fit_region(x_min, x_max, y_scale, sign=1.0):
        x_train = np.linspace(x_min, x_max, 300)
        y_train = x_train * (1 / (1 + np.exp(-x_train)))
        t_train = (x_train - x_min) / (x_max - x_min)
        def loss_fn(betas):
            g_pred = sum([betas[k] * comb(DEGREE, k) * (t_train**k) * ((1 - t_train)**(DEGREE - k)) for k in range(DEGREE + 1)])
            y_pred = sign * g_pred * y_scale
            mred = np.mean(np.abs(y_pred - y_train) / (np.abs(y_train) + 1e-5))
            return np.mean((y_pred - y_train)**2) + mred * 0.5
        res = minimize(loss_fn, np.ones(DEGREE+1)*0.5, bounds=[(0,1)]*(DEGREE+1), method='L-BFGS-B')
        return res.x

    b_neg_fp = fit_region(-3.0, 0.0, 0.3, sign=-1.0)
    b_pos1_fp = fit_region(0.0, 1.0, 0.75, sign=1.0)
    b_pos2_fp = fit_region(1.0, 3.0, 3.0, sign=1.0)
    
    # --- 计算 FP16 理论 MRED ---
    y_fp16 = np.zeros_like(x_eval)
    y_fp16[x_eval < -3.0] = 0.0
    y_fp16[x_eval > 3.0] = x_eval[x_eval > 3.0]
    
    for mask, x_min, x_max, b_fp, scale, sign in [
        ((x_eval >= -3.0) & (x_eval < 0.0), -3.0, 0.0, b_neg_fp, 0.3, -1.0),
        ((x_eval >= 0.0) & (x_eval < 1.0), 0.0, 1.0, b_pos1_fp, 0.75, 1.0),
        ((x_eval >= 1.0) & (x_eval <= 3.0), 1.0, 3.0, b_pos2_fp, 3.0, 1.0)
    ]:
        if mask.any():
            t_in = (x_eval[mask] - x_min) / (x_max - x_min)
            g_raw = sum([b_fp[k] * comb(DEGREE, k) * (t_in**k) * ((1 - t_in)**(DEGREE - k)) for k in range(DEGREE + 1)])
            y_fp16[mask] = sign * g_raw * scale
            
    fp16_mred = np.mean(np.abs(y_fp16 - y_true) / np.abs(y_true))
    
    # --- 阶段 B: 64-bit 离散寻优 ---
    b_neg_int = np.round(b_neg_fp * SEQ_LEN).astype(int)
    b_pos1_int = np.round(b_pos1_fp * SEQ_LEN).astype(int)
    b_pos2_int = np.round(b_pos2_fp * SEQ_LEN).astype(int)
    
    def eval_64bit(b_n, b_p1, b_p2):
        y_out = np.zeros_like(x_eval)
        y_out[x_eval < -3.0] = 0.0
        y_out[x_eval > 3.0] = x_eval[x_eval > 3.0]
        
        for mask, x_min, x_max, b_int, scale, sign in [
            ((x_eval >= -3.0) & (x_eval < 0.0), -3.0, 0.0, b_n, 0.3, -1.0),
            ((x_eval >= 0.0) & (x_eval < 1.0), 0.0, 1.0, b_p1, 0.75, 1.0),
            ((x_eval >= 1.0) & (x_eval <= 3.0), 1.0, 3.0, b_p2, 3.0, 1.0)
        ]:
            if mask.any():
                t_in = (x_eval[mask] - x_min) / (x_max - x_min)
                t_quant = np.round(t_in * SEQ_LEN) / SEQ_LEN
                b_quant = b_int / SEQ_LEN
                g_raw = sum([b_quant[k] * comb(DEGREE, k) * (t_quant**k) * ((1 - t_quant)**(DEGREE - k)) for k in range(DEGREE + 1)])
                g_quant = np.round(g_raw * SEQ_LEN) / SEQ_LEN
                y_out[mask] = sign * g_quant * scale
                
        return np.mean(np.abs(y_out - y_true) / np.abs(y_true))

    best_mred = eval_64bit(b_neg_int, b_pos1_int, b_pos2_int)
    
    # 联合爬山逻辑
    def hill_climb(target_b, idx):
        nonlocal best_mred
        improved = True
        while improved:
            improved = False
            for i in range(len(target_b)):
                for delta in [-1, 1]:
                    test_b = target_b.copy()
                    test_b[i] += delta
                    if 0 <= test_b[i] <= SEQ_LEN:
                        args = [b_neg_int, b_pos1_int, b_pos2_int]
                        args[idx] = test_b
                        test_mred = eval_64bit(*args)
                        if test_mred < best_mred:
                            best_mred = test_mred
                            target_b[:] = test_b
                            improved = True
                            
    hill_climb(b_pos1_int, 1) # 优先优化误差最敏感的小数值正区
    hill_climb(b_pos2_int, 2)
    hill_climb(b_neg_int, 0)
    
    sc64_mred = best_mred
    return fp16_mred, sc64_mred, len(x_eval)

# ==========================================
# 3. 逐层执行并打印报告
# ==========================================
# 收集全模型指标用于最后求平均
all_fp16_mreds = []
all_sc64_mreds = []

for i in range(num_layers):
    fp16_mred, sc64_mred, eval_count = optimize_layer(layer_data[i])
    all_fp16_mreds.append(fp16_mred)
    all_sc64_mreds.append(sc64_mred)
    print(f"Layer {i:<4} | {eval_count:<10} | {fp16_mred:<12.4%} | {sc64_mred:.4%}")

print("-" * 70)
print(f"{'全模型平均 (Mean)':<19} | {np.mean(all_fp16_mreds):<12.4%} | {np.mean(all_sc64_mreds):.4%}")
print("="*70)