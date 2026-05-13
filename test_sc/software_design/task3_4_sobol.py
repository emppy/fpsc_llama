#--- 1. Direct Safetensors Extraction ---
#Loaded Embedding Weight from model.safetensors
#Loaded Layer 0 Gate Proj Weight from model.safetensors
#
#--- 2. Extracting Real SiLU Activations ---
#Token ID: 13 ('.')
#SiLU Input Range: Min = -18.4312, Max = 15.6521
#SiLU Input Variance: 2.1543
#
#--- 3. Triple Baseline Verification (64-bit Sobol + Hybrid BP) ---
#[Real Llama 3.2 Data - Hardware Clamp Range: [-8.0, 8.0]]
#  [Pure BP Math] MAE: 0.000085 | MRED: 0.0215%
#  [SC Hardware ] MAE: 0.003102 | MRED: 1.4582%
#--- 3. Triple Baseline Verification (64-bit Sobol + Hybrid BP) ---
#[Real Llama 3.2 Data - Hardware Clamp Range: [-1.0, 1.0]]
#  [Pure BP Math] MAE: 0.000032 | MRED: 0.5749%
#  [SC Hardware ] MAE: 0.000037 | MRED: 0.8381%

import os
import glob
import torch
import numpy as np
from transformers import AutoTokenizer
from safetensors import safe_open
from scipy.stats import qmc
from math import comb

# =====================================================================
# Configuration & Analytical Math Setup (SiLU / Sigmoid)
# =====================================================================
device = "cpu"

BP_DEGREE = 8
HW_CLAMP_ABS = 8.0  # 硬件级 Clamp 范围 [-8.0, 8.0]

def generate_analytical_sigmoid_coeffs(degree, clamp_abs):
    """
    生成 Sigmoid 函数在 [-clamp_abs, clamp_abs] 映射到 [0, 1] 后的 BP 系数
    """
    coeffs = np.zeros(degree + 1)
    for v in range(degree + 1):
        t = v / degree
        # 将 t [0, 1] 反向映射回真实 x 范围
        x_val = t * (2 * clamp_abs) - clamp_abs
        coeffs[v] = 1.0 / (1.0 + np.exp(-x_val))
    return torch.tensor(coeffs, dtype=torch.float32, device=device)

bp_coeffs_8th = generate_analytical_sigmoid_coeffs(BP_DEGREE, HW_CLAMP_ABS)

def eval_bp_logic(p, coeffs):
    """
    硬件组合逻辑/LUT 模拟：在数字域评估 BP 多项式
    """
    n = len(coeffs) - 1
    res = torch.zeros_like(p)
    for v in range(n + 1):
        res += coeffs[v] * comb(n, v) * (p**v) * ((1-p)**(n-v))
    return res

# =====================================================================
# Hardware Generators (Sobol for Low-Discrepancy SC)
# =====================================================================
class HardwareSobol:
    def __init__(self, sequence_length, device='cpu'):
        self.seq_len = sequence_length
        self.device = device
        sampler = qmc.Sobol(d=1, scramble=False)
        sobol_seq = sampler.random_base2(m=int(np.ceil(np.log2(sequence_length))))[:sequence_length]
        self.sobol_vals = torch.tensor(sobol_seq, dtype=torch.float32, device=device).squeeze()

    def generate_bitstream(self, threshold_tensor):
        # 广播 Sobol 序列并生成比较器输出 (0/1 比特流)
        sobol_expanded = self.sobol_vals.view(-1, *([1] * threshold_tensor.dim()))
        return (threshold_tensor.unsqueeze(0) > sobol_expanded).to(torch.int8)

# =====================================================================
# Triple Baseline Pipelines (SiLU)
# =====================================================================
def silu_pure_bp_math(x, clamp_abs):
    # 1. 硬件 Clamp 防御
    x_clamped = torch.clamp(x, -clamp_abs, clamp_abs)
    
    # 2. 物理映射 [-8, 8] -> [0, 1]
    t_prob = (x_clamped + clamp_abs) / (2 * clamp_abs)
    
    # 3. 理想 BP 评估
    sigmoid_bp = eval_bp_logic(t_prob, bp_coeffs_8th)
    
    # 4. SiLU 最终输出: x * Sigmoid(x)
    return x_clamped * sigmoid_bp

def silu_sc_hardware_simulation(x, clamp_abs, bit_length=64):
    # 1. 硬件 Clamp 
    x_clamped = torch.clamp(x, -clamp_abs, clamp_abs)
    t_prob = (x_clamped + clamp_abs) / (2 * clamp_abs)
    
    # 2. INT8 硬件输入寄存器截断模拟 (模拟 ADC/量化 器精度)
    uint8_levels = 255.0
    t_uint8 = torch.round(t_prob * uint8_levels) / uint8_levels
    
    # 3. 64-bit Sobol 比特流生成
    sobol = HardwareSobol(sequence_length=bit_length, device=device)
    p_bits = sobol.generate_bitstream(t_uint8)
    
    # 4. 计数器 (Popcount) 还原为二进制概率
    p_val = p_bits.float().mean(dim=0)
    
    # 5. 组合逻辑/LUT BP 计算 (等效于数字域计算)
    sigmoid_bp = eval_bp_logic(p_val, bp_coeffs_8th)
    
    # 6. 后端乘法 (二进制乘法器)
    return x_clamped * sigmoid_bp

# =====================================================================
# Main: Execution & Verification against Real Llama 3.2
# =====================================================================
if __name__ == "__main__":
    model_path = "/home/junyang/file/myscripts/llama_3.2"
    
    print("--- 1. Direct Safetensors Extraction ---")
    st_files = glob.glob(os.path.join(model_path, "*.safetensors"))
    if not st_files:
        print("Error: No .safetensors files found.")
        exit()

    embed_weight = None
    gate_proj_weight = None

    for f in st_files:
        with safe_open(f, framework="pt", device="cpu") as st:
            keys = st.keys()
            if "model.embed_tokens.weight" in keys:
                embed_weight = st.get_tensor("model.embed_tokens.weight")
                print(f"Loaded Embedding Weight from {os.path.basename(f)}")
            # SiLU 位于 MLP 的 gate_proj 之后
            if "model.layers.0.mlp.gate_proj.weight" in keys:
                gate_proj_weight = st.get_tensor("model.layers.0.mlp.gate_proj.weight")
                print(f"Loaded Layer 0 Gate Proj Weight from {os.path.basename(f)}")

    if embed_weight is None or gate_proj_weight is None:
        print("Error: Required tensors missing in safetensors.")
        exit()

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        prompt = "Stochastic computing for non-linear activations."
        token_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        last_token_id = token_ids[-1].item()
        token_str = tokenizer.decode([last_token_id])
    except Exception as e:
        print("Tokenizer load failed, using fallback token ID = 13")
        last_token_id = 13
        token_str = "."

    print("\n--- 2. Extracting Real SiLU Activations ---")
    # 真实还原 Llama MLP Layer 0 的 gate_proj 输出
    x_embed = embed_weight[last_token_id].to(device)
    w_gate = gate_proj_weight.to(device)
    x_real = torch.matmul(w_gate, x_embed)

    # 动态硬件量程自适应 (Power-of-2 硬件友好截断)
    power_of_2 = torch.ceil(torch.log2(x_real.abs().max()))
    # 设定一个下限，防止对极其接近 0 的数据过度放大导致非线性溢出
    HW_CLAMP_ABS = max(float(2.0 ** power_of_2), 1.0) 
    
    # 根据动态算出的截断范围，实时生成匹配的 BP 系数
    bp_coeffs_8th = generate_analytical_sigmoid_coeffs(BP_DEGREE, HW_CLAMP_ABS)

    print(f"Token ID: {last_token_id} ('{token_str}')")
    print(f"SiLU Input Range: Min = {x_real.min():.4f}, Max = {x_real.max():.4f}")
    print(f"Dynamic Hardware Clamp Range: [-{HW_CLAMP_ABS}, {HW_CLAMP_ABS}]")
    
    print(f"\n--- 3. Triple Baseline Verification (64-bit Sobol + Hybrid BP) ---")
    
    # 1. Golden FP16
    y_golden_fp16 = torch.nn.functional.silu(x_real.to(torch.float16))
    y_golden = y_golden_fp16.to(torch.float32)
    
    # 2. Pure BP Math
    y_pure_bp = silu_pure_bp_math(x_real, HW_CLAMP_ABS)
    
    # 3. SC Hardware
    y_sc = silu_sc_hardware_simulation(x_real, HW_CLAMP_ABS, bit_length=64)
    
    valid_mask = torch.abs(y_golden) > 0.01 

    
    mae_bp = torch.mean(torch.abs(y_golden - y_pure_bp)).item()
    mred_bp = torch.mean(torch.abs(y_golden[valid_mask] - y_pure_bp[valid_mask]) / torch.abs(y_golden[valid_mask])).item()

    mae_sc = torch.mean(torch.abs(y_golden - y_sc)).item()
    mred_sc = torch.mean(torch.abs(y_golden[valid_mask] - y_sc[valid_mask]) / torch.abs(y_golden[valid_mask])).item()
    
    print(f"[Real Llama 3.2 Data - Hardware Clamp Range: [-{HW_CLAMP_ABS}, {HW_CLAMP_ABS}]]")
    print(f"  [Pure BP Math] MAE: {mae_bp:.6f} | MRED: {mred_bp*100:.4f}%")
    print(f"  [SC Hardware ] MAE: {mae_sc:.6f} | MRED: {mred_sc*100:.4f}%")