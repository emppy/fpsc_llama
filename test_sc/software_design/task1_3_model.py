#--- 2. Extracting Real Activations ---
#Token ID: 13 ('.')
#Data Range  : Min = -0.1118, Max = 0.1079
#Data Variance: 0.0004
#
#--- 3. Running Triple Baseline (64-bit, 128-Bank LFSR) ---
#
#--- 2. Extracting Real Activations ---
#Token ID: 13 ('.')
#Data Range  : Min = -0.1118, Max = 0.1079
#Data Variance: 0.0004
#
#--- 3. Running Triple Baseline (64-bit, 128-Bank LFSR) ---
#[Real Llama 3.2 Data - Input CSR Max: 0.125]
#  [Pure BP Math] MAE: 0.003876 | MRED: 2.7583%
#  [SC Hardware ] MAE: 0.040695 | MRED: 28.9526%
#[Real Llama 3.2 Data - Input CSR Max: 0.125]
#  [Pure BP Math] MAE: 0.003876 | MRED: 2.7583%
#  [SC Hardware ] MAE: 0.006407 | MRED: 4.5570%
#[Real Llama 3.2 Data - Input CSR Max: 0.125]
#  [Pure BP Math] MAE: 0.003876 | MRED: 2.7583%
#  [SC Hardware ] MAE: 0.008495 | MRED: 6.0425%

import os
import glob
import torch
import numpy as np
from transformers import AutoTokenizer
from safetensors import safe_open
from scipy.stats import qmc
from math import comb

# =====================================================================
# Configuration & Hardware Definitions
# =====================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

BP_DEGREE = 8
HW_VAR_MIN_FIT = 0.25   
HW_VAR_MAX = 16.0       

def generate_analytical_plateau_coeffs(degree, x_min):
    y_max_val = 1.0 / np.sqrt(x_min) 
    coeffs = np.zeros(degree + 1)
    for v in range(degree + 1):
        p_clamped = max(v / degree, x_min)
        coeffs[v] = (1.0 / np.sqrt(p_clamped)) / y_max_val
    return torch.tensor(coeffs, dtype=torch.float32, device=device), y_max_val

bp_coeffs_8th, bp_y_max_scale = generate_analytical_plateau_coeffs(BP_DEGREE, HW_VAR_MIN_FIT)

class HardwareLFSR:
    def __init__(self, sequence_length, tensor_shape, group_size=128, device='cpu'):
        self.seq_len = sequence_length
        self.shape = tensor_shape 
        self.device = device
        hidden_size = tensor_shape[0]
        num_groups = hidden_size // group_size
        base_seeds = torch.randint(1, 65535, size=(num_groups,), dtype=torch.int32, device=device)
        self.state = base_seeds.repeat_interleave(group_size)
        self.mask = 0xB400

    def generate_bitstream(self, threshold_tensor):
        bitstream = torch.zeros((self.seq_len, *self.shape), dtype=torch.int8, device=self.device)
        threshold_int = (threshold_tensor * 65535).to(torch.int32)
        for i in range(self.seq_len):
            lsb = self.state & 1
            self.state = self.state >> 1
            self.state = torch.where(lsb == 1, self.state ^ self.mask, self.state)
            bitstream[i] = (threshold_int > self.state).to(torch.int8)
        return bitstream

class HardwareSobol:
    def __init__(self, sequence_length, device='cpu'):
        self.seq_len = sequence_length
        self.device = device
        sampler = qmc.Sobol(d=1, scramble=False)
        m = int(np.ceil(np.log2(sequence_length)))
        sobol_seq = sampler.random_base2(m=m)[:sequence_length]
        self.sobol_vals = torch.tensor(sobol_seq, dtype=torch.float32, device=device).squeeze()

    def generate_bitstream(self, threshold_tensor):
        sobol_expanded = self.sobol_vals.view(-1, *([1] * threshold_tensor.dim()))
        return (threshold_tensor.unsqueeze(0) > sobol_expanded).to(torch.int8)

def eval_bp_logic(p, coeffs):
    n = len(coeffs) - 1
    res = torch.zeros_like(p)
    for v in range(n + 1):
        res += coeffs[v] * comb(n, v) * (p**v) * ((1-p)**(n-v))
    return res

# =====================================================================
# SC Hardware Pipeline
# =====================================================================
# =====================================================================
# SC Hardware Pipeline
# =====================================================================
def rmsnorm_sc_hardware_simulation(x, weight, eps, x_max_fixed, bit_length=64, delay_cycles=8, group_size=128):
    shape = x.shape
    x_norm = torch.clamp(torch.abs(x) / x_max_fixed, 0.0, 1.0)
    
    lfsr = HardwareLFSR(sequence_length=bit_length + delay_cycles, tensor_shape=shape, group_size=group_size, device=device)
    raw_bits = lfsr.generate_bitstream(x_norm)
    squared_stream = raw_bits[delay_cycles:] & raw_bits[:-delay_cycles]
    
    # 架构化简：Adder Tree 输出的就是相对当前 x_max_fixed 的归一化方差！
    ms_prob = squared_stream.to(torch.float32).mean(dim=(0, -1), keepdim=True)
    
    layer_var_max = x_max_fixed ** 2
    v_norm = ms_prob + (eps / layer_var_max)
    
    # 增加移位量上限至 7.0 (支持极小信号的 14-bit 左移)
    k = torch.clamp(torch.floor(-0.5 * torch.log2(v_norm + 1e-9)), min=0.0, max=7.0)
    v_norm_shifted = v_norm * (4.0 ** k)
    
    uint8_levels = 255.0
    v_norm_uint8 = torch.round(v_norm_shifted * uint8_levels) / uint8_levels
    v_norm_clipped = torch.clamp(v_norm_uint8, min=HW_VAR_MIN_FIT, max=1.0)
    
    sobol = HardwareSobol(sequence_length=bit_length, device=device)
    p_bits = sobol.generate_bitstream(v_norm_clipped)
    p_val = p_bits.float().mean(dim=0)
    
    bp_out = eval_bp_logic(p_val, bp_coeffs_8th)
    inv_sqrt = (bp_out * bp_y_max_scale) * (2.0 ** k) / np.sqrt(layer_var_max)
    
    return x * inv_sqrt * weight

# =====================================================================
# Pure BP Mathematical Pipeline
# =====================================================================
def rmsnorm_pure_bp_math(x, weight, eps, x_max_fixed):
    layer_var_max = x_max_fixed ** 2
    var_fp = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    v_norm = (var_fp + eps) / layer_var_max
    
    k = torch.clamp(torch.floor(-0.5 * torch.log2(v_norm + 1e-9)), min=0.0, max=7.0)
    v_norm_shifted = v_norm * (4.0 ** k)
    v_norm_clipped = torch.clamp(v_norm_shifted, min=HW_VAR_MIN_FIT, max=1.0)
    
    bp_out = eval_bp_logic(v_norm_clipped, bp_coeffs_8th)
    inv_sqrt = (bp_out * bp_y_max_scale) * (2.0 ** k) / np.sqrt(layer_var_max)
    
    return x * inv_sqrt * weight

# =====================================================================
# Main: Zero-OOM Real Data Extraction & Evaluation
# =====================================================================
if __name__ == "__main__":
    model_path = "/home/junyang/file/myscripts/llama_3.2"
    
    print("--- 1. Bypassing OOM: Direct Safetensors Extraction ---")
    st_files = glob.glob(os.path.join(model_path, "*.safetensors"))
    if not st_files:
        print("Error: No .safetensors files found in the directory.")
        exit()

    embed_weight = None
    rmsnorm_weight = None

    # Scan through safetensors files to pluck out exactly the 2 tensors we need
    for f in st_files:
        with safe_open(f, framework="pt", device="cpu") as st:
            keys = st.keys()
            if "model.embed_tokens.weight" in keys:
                embed_weight = st.get_tensor("model.embed_tokens.weight")
                print(f"Found Embedding Weight in {os.path.basename(f)}")
            if "model.layers.0.input_layernorm.weight" in keys:
                rmsnorm_weight = st.get_tensor("model.layers.0.input_layernorm.weight")
                print(f"Found Layer 0 RMSNorm Weight in {os.path.basename(f)}")

    if embed_weight is None or rmsnorm_weight is None:
        print("Error: Could not find the required tensor keys in the safetensors.")
        exit()

    # Get real token IDs using the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompt = "Hardware acceleration for Stochastic Computing is awesome."
    token_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
    
    # Emulate the forward pass of Layer 0 visually: 
    # Token IDs -> Embedding -> x_real (Input to RMSNorm)
    print("\n--- 2. Extracting Real Activations ---")
    
    last_token_id = token_ids[-1].item()
    x_real = embed_weight[last_token_id].to(device)
    w_real = rmsnorm_weight.to(device)
    eps_real = 1e-5 

    print(f"Token ID: {last_token_id} ('{tokenizer.decode([last_token_id])}')")
    print(f"Data Range  : Min = {x_real.min():.4f}, Max = {x_real.max():.4f}")
    print(f"Data Variance: {x_real.var():.4f}")
    
    # 优化：硬件友好的 2 的幂次动态量程 (Tight Power-of-2 Bounds)
    # 对于 max = 0.1079，这个算出来会是 0.125，完美贴合！
    power_of_2 = torch.ceil(torch.log2(x_real.abs().max()))
    csr_x_max = float(2.0 ** power_of_2)
    
    print(f"\n--- 3. Running Triple Baseline (64-bit, 128-Bank LFSR) ---")
    
    # 【Bug Fix】修复了 Golden 真值缺失权重的致命问题
    var_fp16 = x_real.to(torch.float16).pow(2).mean(-1, keepdim=True)
    y_golden_fp16 = (x_real.to(torch.float16) * torch.rsqrt(var_fp16 + eps_real)) * w_real.to(torch.float16)
    y_golden = y_golden_fp16.to(torch.float32)
    
    # Pure BP Math
    y_pure_bp = rmsnorm_pure_bp_math(x_real, w_real, eps_real, csr_x_max)
    
    # SC Hardware 
    y_sc = rmsnorm_sc_hardware_simulation(x_real, w_real, eps_real, x_max_fixed=csr_x_max, bit_length=64, delay_cycles=8, group_size=128)
    
    # Metrics Calculation
    mae_bp = torch.mean(torch.abs(y_golden - y_pure_bp)).item()
    mred_bp = torch.mean(torch.abs(y_golden - y_pure_bp) / (torch.abs(y_golden) + 1e-9)).item()

    mae_sc = torch.mean(torch.abs(y_golden - y_sc)).item()
    mred_sc = torch.mean(torch.abs(y_golden - y_sc) / (torch.abs(y_golden) + 1e-9)).item()
    
    print(f"[Real Llama 3.2 Data - Input CSR Max: {csr_x_max}]")
    print(f"  [Pure BP Math] MAE: {mae_bp:.6f} | MRED: {mred_bp*100:.4f}%")
    print(f"  [SC Hardware ] MAE: {mae_sc:.6f} | MRED: {mred_sc*100:.4f}%")