#2. 启动 FPSC 硬件架构对比仿真 (LFSR + Sobol + PWM 优化)...
#======================================================================
#[Pure Math Polynomial (Theoretical Limit)]
#  MAE       : 0.003877
#  RMSE      : 0.006032
#  MRED      : 2.7584%
#
#[FPSC Hardware (LFSR + Sobol + PWM)]
#  MAE       : 0.001565
#  RMSE      : 0.002920
#  MRED      : 1.1392%

import os
import glob
import torch
import numpy as np
from transformers import AutoTokenizer
from safetensors import safe_open
from scipy.stats import qmc
from math import comb
import warnings
warnings.filterwarnings('ignore')

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# 硬件配置
# ============================================================
BIT_LENGTH = 64
BP_DEGREE = 8
GROUP_SIZE = 128     
DELAY = 8            
HW_VAR_MIN_FIT = 0.25

# ============================================================
# 硬件发生器：LFSR, Sobol, 与终极杀器 PWM
# ============================================================
class HardwareLFSR:
    def __init__(self, seq_len, shape_dim, group_size=128):
        self.seq_len = seq_len
        self.group_size = group_size
        self.hidden = shape_dim
        num_groups = max(1, self.hidden // group_size)
        self.state = torch.randint(1, 65535, (num_groups,), dtype=torch.int32, device=device)
        self.mask = 0xB400
        self.xor_mask = (torch.arange(self.hidden, device=device) * 2654435761 % 65535).int()

    def generate(self, prob_tensor):
        bitstream = torch.zeros((self.seq_len, self.hidden), dtype=torch.int8, device=device)
        threshold = (prob_tensor * 65535).int()
        for t in range(self.seq_len):
            lsb = self.state & 1
            self.state = self.state >> 1
            self.state = torch.where(lsb == 1, self.state ^ self.mask, self.state)
            expanded = self.state.repeat_interleave(self.group_size)[:self.hidden]
            permuted = expanded ^ self.xor_mask
            bitstream[t] = (threshold > permuted).to(torch.int8)
        return bitstream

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
    终极优化：确定性脉冲宽调发生器 (Deterministic SC)
    物理实现：一个简单的 6-bit 时钟计数器 + 比较器
    """
    def __init__(self, seq_len):
        self.seq_len = seq_len
        self.counter = torch.arange(seq_len, device=device)

    def generate(self, prob_tensor):
        # 产生连续的 1 (温度计编码)，彻底消除标量的随机波动
        threshold = torch.round(prob_tensor * self.seq_len).int()
        return (self.counter.unsqueeze(1) < threshold.unsqueeze(0)).to(torch.int8)

# ============================================================
# 硬件组合逻辑：BP 查找表
# ============================================================
def generate_bp_coeffs(degree, x_min):
    y_max = 1.0 / np.sqrt(x_min)  
    coeffs = np.zeros(degree + 1)
    for v in range(degree + 1):
        p = max(v / degree, x_min)
        coeffs[v] = (1.0 / np.sqrt(p)) / y_max
    return torch.tensor(coeffs, dtype=torch.float32, device=device), y_max

bp_coeffs, bp_scale = generate_bp_coeffs(BP_DEGREE, HW_VAR_MIN_FIT)

# ============================================================
# FPSC 终极混合硬件流水线
# ============================================================
def rmsnorm_fpsc_hardware(x, weight, eps, x_max):
    hidden_dim = x.shape[0]

    # --- 阶段 A：MAC 计算 (LFSR 乘加，完美保持) ---
    x_norm = torch.clamp(torch.abs(x) / x_max, 0.0, 1.0)
    lfsr_vec = HardwareLFSR(BIT_LENGTH + DELAY, hidden_dim, GROUP_SIZE)
    bits_x = lfsr_vec.generate(x_norm)
    
    sq_bits = bits_x[DELAY:] & bits_x[:-DELAY] 
    var_prob = sq_bits.float().mean() 
    v = var_prob * (x_max**2) + eps

    # --- 阶段 B：FP16 指数与 INT8 屏障 ---
    m_v, e_v = torch.frexp(v.unsqueeze(0))
    m_v, e_v = m_v.squeeze(0), e_v.squeeze(0)
    is_odd = (e_v % 2 != 0)
    e_adj = e_v + is_odd.int()
    m_adj = m_v * (0.5 ** is_odd.int()) 
    
    m_int8 = torch.round(m_adj * 255.0) / 255.0
    m_int8 = torch.clamp(m_int8, HW_VAR_MIN_FIT, 1.0)

    # --- 阶段 C：BP 计算 (利用 Sobol) ---
    sobol_scalar = HardwareSobol(BIT_LENGTH)
    p_bits = sobol_scalar.generate(m_int8.view(1)).squeeze(1) 

    streams = []
    for i in range(BP_DEGREE):
        streams.append(torch.roll(p_bits, shifts=i, dims=0))
    streams = torch.stack(streams, dim=0) 
    
    k_sel = streams.sum(dim=0).long() 
    bp_out = bp_coeffs[k_sel].mean() 

    # --- 阶段 D：【终极优化】尾数 SC 乘法阵列 ---
    m_x, e_x = torch.frexp(x)
    s_x = torch.sign(m_x)
    abs_mx = torch.abs(m_x) 

    # 向量端 M_x：使用标准 Sobol
    sobol_vec = HardwareSobol(BIT_LENGTH)
    bits_mx = sobol_vec.generate(abs_mx) # [64, 4096]

    # 标量端 BP_out：使用 PWM 计数器，彻底清零标量抖动！
    pwm_scalar = HardwarePWM(BIT_LENGTH)
    bits_bp = pwm_scalar.generate(bp_out.view(1)) # [64, 1]

    # AND 门阵列完美相乘 (相当于对 Sobol 流进行确定性前缀截断)
    bits_y = bits_mx & bits_bp 
    m_y = bits_y.float().mean(dim=0)

    # --- 阶段 E：FP16 指数重构 ---
    y = s_x * (m_y * bp_scale) * (2.0 ** (e_x - e_adj // 2)) * weight
    return y

def rmsnorm_fp16(x, weight, eps):
    var = x.to(torch.float16).pow(2).mean(-1, keepdim=True)
    return (x * torch.rsqrt(var + eps)) * weight

def rmsnorm_math_hybrid(x, weight, eps, x_max):
    v = (x / x_max).pow(2).mean() * (x_max**2) + eps
    m_v, e_v = torch.frexp(v.unsqueeze(0))
    m_v, e_v = m_v.squeeze(0), e_v.squeeze(0)
    is_odd = (e_v % 2 != 0)
    e_adj = e_v + is_odd.int()
    m_adj = m_v * (0.5 ** is_odd.int()) 
    bp_ideal = sum([bp_coeffs[k] * comb(BP_DEGREE, k) * (m_adj**k) * ((1-m_adj)**(BP_DEGREE-k)) for k in range(BP_DEGREE + 1)])
    m_x, e_x = torch.frexp(x)
    y_math = torch.sign(m_x) * (torch.abs(m_x) * bp_ideal * bp_scale) * (2.0 ** (e_x - e_adj // 2)) * weight
    return y_math

# ============================================================
# 执行验证与评估
# ============================================================
if __name__ == "__main__":
    # 锁死种子，符合硬件开机复位状态
    torch.manual_seed(42)
    np.random.seed(42)

    model_path = "/home/junyang/file/myscripts/llama_3.2"
    print("="*70)
    print("1. 抓取真实 Llama 3.2 数据...")
    print("="*70)
    
    try:
        embed_weight, rmsnorm_weight = None, None
        st_files = glob.glob(os.path.join(model_path, "*.safetensors"))
        for f in st_files:
            with safe_open(f, framework="pt", device="cpu") as st:
                if "model.embed_tokens.weight" in st.keys():
                    embed_weight = st.get_tensor("model.embed_tokens.weight")
                if "model.layers.0.input_layernorm.weight" in st.keys():
                    rmsnorm_weight = st.get_tensor("model.layers.0.input_layernorm.weight")

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        token_id = tokenizer("Hardware FP16 Stochastic Computing is revolutionary.", return_tensors="pt")["input_ids"][0][-1].item()
        
        x_real = embed_weight[token_id].to(device, dtype=torch.float32)
        w_real = rmsnorm_weight.to(device, dtype=torch.float32)
    except Exception as e:
        print(f"数据加载失败，采用标准高斯随机模拟 Llama 维数。错误: {e}")
        x_real = torch.randn(4096, device=device) * 0.05
        w_real = torch.ones_like(x_real)

    power = torch.ceil(torch.log2(x_real.abs().max()))
    x_max = float(2 ** power)
    eps = 1e-5

    print("\n" + "="*70)
    print("2. 启动 FPSC 硬件架构对比仿真 (LFSR + Sobol + PWM 优化)...")
    print("="*70)

    y_fp16 = rmsnorm_fp16(x_real, w_real, eps)
    y_math = rmsnorm_math_hybrid(x_real, w_real, eps, x_max)
    y_fpsc = rmsnorm_fpsc_hardware(x_real, w_real, eps, x_max)

    def print_metrics(name, y_pred, y_true):
        mae = torch.mean(torch.abs(y_pred - y_true)).item()
        rmse = torch.sqrt(torch.mean((y_pred - y_true)**2)).item()
        rel_err = torch.mean(torch.abs(y_pred - y_true) / (torch.abs(y_true) + 1e-9)).item()
        print(f"[{name}]")
        print(f"  MAE       : {mae:.6f}")
        print(f"  RMSE      : {rmse:.6f}")
        print(f"  MRED      : {rel_err*100:.4f}%\n")

    print_metrics("Pure Math Polynomial (Theoretical Limit)", y_math, y_fp16)
    print_metrics("FPSC Hardware (LFSR + Sobol + PWM)", y_fpsc, y_fp16)