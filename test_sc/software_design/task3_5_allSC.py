#[Pure Math Polynomial (Theoretical Limit)]
#  MAE       : 0.000001
#  RMSE      : 0.000002
#  MRED      : 0.0237%
#
#[FPSC Hardware (Mantissa SC + PWM Barrier)]
#  MAE       : 0.000196
#  RMSE      : 0.000293
#  MRED      : 4.3762%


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
# 硬件发生器：Sobol 与终极杀器 PWM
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
    """ 
    确定性脉冲宽调发生器 (PWM)
    硬件开销：极简 6-bit 顺序计数器 + 比较器，彻底清零标量抖动
    """
    def __init__(self, seq_len):
        self.seq_len = seq_len
        self.counter = torch.arange(seq_len, device=device)

    def generate(self, prob_tensor):
        threshold = torch.round(prob_tensor * self.seq_len).int()
        return (self.counter.unsqueeze(1) < threshold.unsqueeze(0)).to(torch.int8)

# ============================================================
# FPSC 终极混合硬件流水线 (SiLU)
# ============================================================
def silu_fp16(x):
    return torch.nn.functional.silu(x.to(torch.float16)).to(torch.float32)

def silu_math_hybrid(x, bp_coeffs, hw_clamp):
    """纯数学理论极限，无任何物理抖动"""
    x_clamped = torch.clamp(x, -hw_clamp, hw_clamp)
    t_prob = (x_clamped + hw_clamp) / (2 * hw_clamp)
    
    # 理论多项式拟合 Sigmoid
    bp_ideal = sum([bp_coeffs[k] * comb(BP_DEGREE, k) * (t_prob**k) * ((1-t_prob)**(BP_DEGREE-k)) for k in range(BP_DEGREE + 1)])
    
    # FP16 分离与重构
    m_x, e_x = torch.frexp(x)
    s_x = torch.sign(m_x)
    abs_mx = torch.abs(m_x)
    
    # y = Sign * (Mantissa * Sigmoid) * 2^Exponent
    y_math = s_x * (abs_mx * bp_ideal) * (2.0 ** e_x)
    return y_math

def silu_fpsc_hardware(x, bp_coeffs, hw_clamp):
    """严格硬件连线逻辑仿真"""
    # --- 阶段 A：前端映射与 Sigmoid BP 计算 ---
    x_clamped = torch.clamp(x, -hw_clamp, hw_clamp)
    t_prob = (x_clamped + hw_clamp) / (2 * hw_clamp)
    
    sobol_in = HardwareSobol(BIT_LENGTH)
    p_bits = sobol_in.generate(t_prob) # [64, N]
    
    # DFF 移位链与加法树 (生成 0~8 的 LUT 地址)
    streams = []
    for i in range(BP_DEGREE):
        streams.append(torch.roll(p_bits, shifts=i, dims=0))
    streams = torch.stack(streams, dim=0) 
    
    k_sel = streams.sum(dim=0).long() 
    bp_out_stream = bp_coeffs[k_sel]
    bp_out = bp_out_stream.mean(dim=0) # 得到极其精准的 Sigmoid 纯数字结果
    
    # --- 阶段 B：FP16 指数保留与尾数 SC 乘法 (Mantissa MAC) ---
    m_x, e_x = torch.frexp(x)
    s_x = torch.sign(m_x)
    abs_mx = torch.abs(m_x) 
    
    # 尾数 M_x 使用 Sobol，保留绝佳精度
    sobol_mx = HardwareSobol(BIT_LENGTH)
    bits_mx = sobol_mx.generate(abs_mx) # [64, N]
    
    # Sigmoid BP_out 使用 PWM 计数器，彻底清零相乘时的物理抖动！
    pwm_bp = HardwarePWM(BIT_LENGTH)
    bits_bp = pwm_bp.generate(bp_out) # [64, N]
    
    # AND 门阵列完成零底噪相乘
    bits_y = bits_mx & bits_bp 
    m_y = bits_y.float().mean(dim=0)
    
    # --- 阶段 C：FP16 指数重构 ---
    y = s_x * m_y * (2.0 ** e_x)
    return y

# ============================================================
# 执行验证与评估
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    model_path = "/home/junyang/file/myscripts/llama_3.2"
    print("="*70)
    print("1. 抓取真实 Llama 3.2 门控网络 (Gate Proj) 数据...")
    print("="*70)
    
    try:
        embed_weight, gate_proj_weight = None, None
        st_files = glob.glob(os.path.join(model_path, "*.safetensors"))
        for f in st_files:
            with safe_open(f, framework="pt", device="cpu") as st:
                if "model.embed_tokens.weight" in st.keys():
                    embed_weight = st.get_tensor("model.embed_tokens.weight")
                if "model.layers.0.mlp.gate_proj.weight" in st.keys():
                    gate_proj_weight = st.get_tensor("model.layers.0.mlp.gate_proj.weight")

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        token_id = tokenizer("FPSC SiLU architecture seamlessly integrates mantissa computation.", return_tensors="pt")["input_ids"][0][-1].item()
        
        x_embed = embed_weight[token_id].to(device, dtype=torch.float32)
        w_gate = gate_proj_weight.to(device, dtype=torch.float32)
        x_real = torch.matmul(w_gate, x_embed)
    except Exception as e:
        print(f"数据加载失败，采用模拟 Llama 维数。错误: {e}")
        x_real = torch.randn(4096, device=device) * 1.5

    power_of_2 = np.ceil(np.log2(np.abs(x_real.cpu().numpy()).max()))
    HW_CLAMP_ABS = max(float(2.0 ** power_of_2), 1.0)
    print(f"数据通道数: {x_real.shape[0]}")
    print(f"动态截断范围 (Dynamic Clamp): [-{HW_CLAMP_ABS}, {HW_CLAMP_ABS}]")

    print("\n" + "="*70)
    print("2. 硬件预处理：纯 SC 拟合 Sigmoid 伯恩斯坦多项式...")
    print("="*70)
    def fit_sigmoid_bp():
        x_train = np.linspace(-HW_CLAMP_ABS, HW_CLAMP_ABS, 300)
        y_train = 1 / (1 + np.exp(-x_train))  # 目标是 Sigmoid，不是 SiLU
        t_train = (x_train + HW_CLAMP_ABS) / (2 * HW_CLAMP_ABS)
        def loss_fn(betas):
            g_pred = sum([betas[k] * comb(BP_DEGREE, k) * (t_train**k) * ((1 - t_train)**(BP_DEGREE - k)) for k in range(BP_DEGREE + 1)])
            return np.mean((g_pred - y_train)**2)
        res = minimize(loss_fn, np.ones(BP_DEGREE+1)*0.5, bounds=[(0,1)]*(BP_DEGREE+1))
        return torch.tensor(res.x, dtype=torch.float32, device=device)
    
    bp_coeffs = fit_sigmoid_bp()

    print("\n" + "="*70)
    print("3. 启动 FPSC SiLU 硬件架构仿真 (Sobol + PWM 优化)...")
    print("="*70)

    y_fp16 = silu_fp16(x_real)
    y_math = silu_math_hybrid(x_real, bp_coeffs, HW_CLAMP_ABS)
    y_fpsc = silu_fpsc_hardware(x_real, bp_coeffs, HW_CLAMP_ABS)

    def print_metrics(name, y_pred, y_true):
        # 使用掩码避免极近零点引起的相对误差除 0 爆炸
        valid_mask = torch.abs(y_true) > 1e-3
        mae = torch.mean(torch.abs(y_pred - y_true)).item()
        rmse = torch.sqrt(torch.mean((y_pred - y_true)**2)).item()
        rel_err = torch.mean(torch.abs(y_pred[valid_mask] - y_true[valid_mask]) / torch.abs(y_true[valid_mask])).item()
        print(f"[{name}]")
        print(f"  MAE       : {mae:.6f}")
        print(f"  RMSE      : {rmse:.6f}")
        print(f"  MRED      : {rel_err*100:.4f}%\n")

    print_metrics("Pure Math Polynomial (Theoretical Limit)", y_math, y_fp16)
    print_metrics("FPSC Hardware (Mantissa SC + PWM Barrier)", y_fpsc, y_fp16)