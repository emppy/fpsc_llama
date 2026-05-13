#[Pure Math Polynomial (Theoretical Limit)]
#  MAE       : 0.000000
#  MRED      : 0.1177%
#
#[FPSC Hardware (Dual BP + PWM/Sobol MAC)]
#  MAE       : 0.000010
#  MRED      : 4.3836%

import os
import glob
import torch
import numpy as np
from transformers import AutoTokenizer
from safetensors import safe_open
from scipy.stats import qmc
from scipy.optimize import minimize
from math import comb
import warnings
warnings.filterwarnings('ignore')

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 硬件配置
# ============================================================
BIT_LENGTH = 64
BP_DEGREE = 8

# ============================================================
# 硬件发生器：Sobol 与 PWM 标量阵列
# ============================================================
class HardwareSobol:
    def __init__(self, seq_len):
        self.seq_len = seq_len
        sampler = qmc.Sobol(d=1, scramble=False)
        sobol_seq = sampler.random_base2(m=int(np.ceil(np.log2(seq_len))))[:seq_len]
        self.sobol_vals = torch.tensor(sobol_seq, dtype=torch.float32, device=device).squeeze()

    def generate(self, prob_tensor):
        expanded_sobol = self.sobol_vals.view(-1, *([1] * prob_tensor.dim()))
        return (prob_tensor.unsqueeze(0) > expanded_sobol).to(torch.int8)

class HardwarePWM:
    def __init__(self, seq_len):
        self.seq_len = seq_len
        self.counter = torch.arange(seq_len, device=device)

    def generate(self, prob_tensor):
        threshold = torch.round(prob_tensor * self.seq_len).int()
        return (self.counter.unsqueeze(1) < threshold.unsqueeze(0)).to(torch.int8)

# ============================================================
# FPSC 硬件流水线 (Softmax)
# ============================================================
def softmax_fp16(x):
    # 黄金基准
    x_fp16 = x.to(torch.float16)
    x_max = torch.max(x_fp16)
    exp_x = torch.exp(x_fp16 - x_max)
    return (exp_x / torch.sum(exp_x)).to(torch.float32)

def softmax_math_hybrid(x, bp_exp_coeffs, bp_inv_coeffs):
    """纯数学理论极限 (验证 Base-2 分离法的准确性)"""
    x_max = torch.max(x)
    x_norm = x - x_max
    
    # 1. Base-2 指数分离
    y = x_norm / np.log(2.0)
    I = torch.floor(y)
    F = y - I  # F in [0, 1)
    
    # 2. Exp BP 多项式 (理论计算 2^F / 2)
    M_exp = sum([bp_exp_coeffs[k] * comb(BP_DEGREE, k) * (F**k) * ((1-F)**(BP_DEGREE-k)) for k in range(BP_DEGREE + 1)])
    exp_val = M_exp * (2.0 ** (I + 1))
    
    # 3. 求和与反比例 BP
    S = torch.sum(exp_val)
    M_S, E_S = torch.frexp(S.unsqueeze(0))
    M_S, E_S = M_S.squeeze(0), E_S.squeeze(0)
    
    t_S = (M_S - 0.5) * 2.0 # 映射 [0.5, 1) 到 [0, 1) 给 BP
    M_invS = sum([bp_inv_coeffs[k] * comb(BP_DEGREE, k) * (t_S**k) * ((1-t_S)**(BP_DEGREE-k)) for k in range(BP_DEGREE + 1)])
    
    # 4. 重构
    # scale = 4.0 是因为两个 BP 都除以了 2 (1/2 * 1/2 = 1/4)
    y_math = (M_exp * M_invS) * (2.0 ** (I - E_S + 2))
    return y_math

def softmax_fpsc_hardware(x, bp_exp_coeffs, bp_inv_coeffs):
    """严格 FPSC 硬件连线仿真 (Sobol + PWM)"""
    x_max = torch.max(x)
    x_norm = x - x_max
    
    # ---------------- 阶段 A：Exp 尾数计算 ----------------
    y = x_norm / np.log(2.0)
    I = torch.floor(y)
    F = y - I  # 完美概率值 F in [0, 1)
    
    sobol_exp = HardwareSobol(BIT_LENGTH)
    p_bits_F = sobol_exp.generate(F) 
    
    streams_F = [torch.roll(p_bits_F, shifts=i, dims=0) for i in range(BP_DEGREE)]
    k_sel_F = torch.stack(streams_F, dim=0).sum(dim=0).long() 
    M_exp = bp_exp_coeffs[k_sel_F].mean(dim=0)
    
    # ---------------- 阶段 B：数字求和与 Inv BP ----------------
    exp_val = M_exp * (2.0 ** (I + 1))
    S = torch.sum(exp_val)
    
    M_S, E_S = torch.frexp(S.unsqueeze(0))
    M_S, E_S = M_S.squeeze(0), E_S.squeeze(0)
    
    t_S = (M_S - 0.5) * 2.0 
    
    sobol_inv = HardwareSobol(BIT_LENGTH)
    p_bits_S = sobol_inv.generate(t_S.view(1)).squeeze(1) 
    
    streams_S = [torch.roll(p_bits_S, shifts=i, dims=0) for i in range(BP_DEGREE)]
    k_sel_S = torch.stack(streams_S, dim=0).sum(dim=0).long()
    M_invS = bp_inv_coeffs[k_sel_S].mean()
    
    # ---------------- 阶段 C：PWM + Sobol 终极 MAC ----------------
    # M_exp 是向量，使用 Sobol
    sobol_mac = HardwareSobol(BIT_LENGTH)
    bits_mx = sobol_mac.generate(M_exp) 
    
    # M_invS 是标量，使用 PWM，零底噪截断！
    pwm_mac = HardwarePWM(BIT_LENGTH)
    bits_bp = pwm_mac.generate(M_invS.view(1)) 
    
    bits_y = bits_mx & bits_bp 
    M_res = bits_y.float().mean(dim=0)
    
    # ---------------- 阶段 D：指数拼接 ----------------
    y_out = M_res * (2.0 ** (I - E_S + 2))
    return y_out

# ============================================================
# 执行验证与评估
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    model_path = "/home/junyang/file/myscripts/llama_3.2"
    print("="*70)
    print("1. 抓取真实 Llama 数据 (模拟 Attention Score)...")
    print("="*70)
    
    # 因为 Attention Score 是 Q 和 K 的点乘，这里用真实的高方差高斯分布模拟
    # 序列长度设为 4096
    x_real = (torch.randn(4096, device=device) * 2.5) 

    print("\n" + "="*70)
    print("2. 硬件预处理：拟合 Exp 与 Inverse 伯恩斯坦多项式...")
    print("="*70)
    
    def fit_exp_bp():
        x_train = np.linspace(0, 1, 200)
        y_train = (2**x_train) / 2.0  # target: 2^F / 2
        def loss_fn(betas):
            g_pred = sum([betas[k] * comb(BP_DEGREE, k) * (x_train**k) * ((1 - x_train)**(BP_DEGREE - k)) for k in range(BP_DEGREE + 1)])
            return np.mean((g_pred - y_train)**2)
        res = minimize(loss_fn, np.ones(BP_DEGREE+1)*0.75, bounds=[(0,1)]*(BP_DEGREE+1))
        return torch.tensor(res.x, dtype=torch.float32, device=device)

    def fit_inv_bp():
        x_train = np.linspace(0, 1, 200) # t_S in [0, 1]
        real_M_S = x_train / 2.0 + 0.5   # M_S in [0.5, 1]
        y_train = (1.0 / real_M_S) / 2.0 # target: (1/M_S) / 2
        def loss_fn(betas):
            g_pred = sum([betas[k] * comb(BP_DEGREE, k) * (x_train**k) * ((1 - x_train)**(BP_DEGREE - k)) for k in range(BP_DEGREE + 1)])
            return np.mean((g_pred - y_train)**2)
        res = minimize(loss_fn, np.ones(BP_DEGREE+1)*0.75, bounds=[(0,1)]*(BP_DEGREE+1))
        return torch.tensor(res.x, dtype=torch.float32, device=device)

    bp_exp_coeffs = fit_exp_bp()
    bp_inv_coeffs = fit_inv_bp()

    print("\n" + "="*70)
    print("3. 启动 FPSC Softmax 硬件架构仿真...")
    print("="*70)

    y_fp16 = softmax_fp16(x_real)
    y_math = softmax_math_hybrid(x_real, bp_exp_coeffs, bp_inv_coeffs)
    y_fpsc = softmax_fpsc_hardware(x_real, bp_exp_coeffs, bp_inv_coeffs)

    def print_metrics(name, y_pred, y_true):
        # 过滤掉 Softmax 中极小的概率值（< 1e-4），防止除 0 爆炸
        valid_mask = y_true > 1e-4
        mae = torch.mean(torch.abs(y_pred - y_true)).item()
        rel_err = torch.mean(torch.abs(y_pred[valid_mask] - y_true[valid_mask]) / y_true[valid_mask]).item()
        print(f"[{name}]")
        print(f"  MAE       : {mae:.6f}")
        print(f"  MRED      : {rel_err*100:.4f}%\n")

    print_metrics("Pure Math Polynomial (Theoretical Limit)", y_math, y_fp16)
    print_metrics("FPSC Hardware (Dual BP + PWM/Sobol MAC)", y_fpsc, y_fp16)