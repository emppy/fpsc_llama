#--- Hardware Architecture Sweep (64-bit SC) ---
#Group Size   | LFSR Count   | Mean MRED    | Max MRED (Worst)D (Worst)
#--------------------------------------------------------------------
#4096         | 1            | 12.97%       |  48.30%
#1024         | 4            |  5.76%       |  15.16%
#256          | 16           |  3.58%       |   8.83%
#128          | 32           |  2.54%       |   5.59%
#64           | 64           |  2.46%       |   5.59%
#32           | 128          |  2.86%       |   3.98%
#8            | 512          |  2.70%       |   3.98%
#1            | 4096         |  2.46%       |   3.98%

import torch
import numpy as np
from scipy.stats import qmc
from math import comb

device = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================================
# Core Architecture Components (Bypassing OOM)
# =====================================================================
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
        self.group_size = group_size
        
        hidden_size = tensor_shape[0]
        num_groups = hidden_size // group_size
        
        # 1. 物理 LFSR 实例化：全局只保留极少量的 LFSR（例如 32 个）
        self.base_state = torch.randint(1, 65535, size=(num_groups,), dtype=torch.int32, device=device)
        self.mask = 0xB400
        
        # 2. 零面积反相网络 (Hardwired Q/Q-bar Routing)
        # 为 4096 个通道生成固定的 16-bit 异或掩码。在硬件上这只是接线选择。
        # 使用哈希乘数打散，确保相邻通道的连线方式截然不同
        self.fixed_xor_masks = (torch.arange(hidden_size, device=device) * 2654435761 % 65535).to(torch.int32)

    def generate_bitstream(self, threshold_tensor):
        bitstream = torch.zeros((self.seq_len, *self.shape), dtype=torch.int8, device=self.device)
        threshold_int = (threshold_tensor * 65535).to(torch.int32)
        
        for i in range(self.seq_len):
            lsb = self.base_state & 1
            self.base_state = self.base_state >> 1
            self.base_state = torch.where(lsb == 1, self.base_state ^ self.mask, self.base_state)
            
            # 硬件物理连线模拟：
            # 先把 32 个 LFSR 状态扇出到 4096 个通道
            expanded_state = self.base_state.repeat_interleave(self.group_size)
            # 通过固定的 XOR 掩码模拟 Q/Q-bar 混合接线
            permuted_state = expanded_state ^ self.fixed_xor_masks
            
            bitstream[i] = (threshold_int > permuted_state).to(torch.int8)
            
        return bitstream

class HardwareSobol:
    def __init__(self, sequence_length, device='cpu'):
        self.seq_len = sequence_length
        self.device = device
        sampler = qmc.Sobol(d=1, scramble=False)
        sobol_seq = sampler.random_base2(m=int(np.ceil(np.log2(sequence_length))))[:sequence_length]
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

def rmsnorm_sc_hardware_simulation(x, weight, eps, x_max_fixed, bit_length, delay_cycles, group_size):
    shape = x.shape
    x_norm = torch.clamp(torch.abs(x) / x_max_fixed, 0.0, 1.0)
    
    lfsr = HardwareLFSR(sequence_length=bit_length + delay_cycles, tensor_shape=shape, group_size=group_size, device=device)
    raw_bits = lfsr.generate_bitstream(x_norm)
    squared_stream = raw_bits[delay_cycles:] & raw_bits[:-delay_cycles]
    
    ms_prob = squared_stream.to(torch.float32).mean(dim=(0, -1), keepdim=True)
    layer_var_max = x_max_fixed ** 2
    v_norm = ms_prob + (eps / layer_var_max)
    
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
# Main: Architecture Space Exploration (group_size sweep)
# =====================================================================
if __name__ == "__main__":
    # 使用之前提取的真实 Llama 3.2 数据特征 (模拟)
    hidden_size = 4096 
    bit_len = 64
    delay = 8
    
    # 我们用一个极小方差的正态分布来严谨等效你刚才提出来的真实特征
    # 保证测试条件的稳定复现
    torch.manual_seed(100) 
    x_real = torch.randn(hidden_size, device=device) * 0.02
    w_real = torch.ones(hidden_size, device=device) * 0.5
    eps_real = 1e-5
    
    power_of_2 = torch.ceil(torch.log2(x_real.abs().max()))
    csr_x_max = float(2.0 ** power_of_2)
    
    var_fp16 = x_real.to(torch.float16).pow(2).mean(-1, keepdim=True)
    y_golden = (x_real.to(torch.float16) * torch.rsqrt(var_fp16 + eps_real)) * w_real.to(torch.float16)
    y_golden = y_golden.to(torch.float32)

    # 扫描不同的硬件复用粒度
    group_sizes_to_test = [4096, 1024, 256, 128, 64, 32, 8, 1]
    num_trials = 20 # 模拟 20 次不同的随机种子开机
    
    print(f"--- Hardware Architecture Sweep (64-bit SC) ---")
    print(f"{'Group Size':<12} | {'LFSR Count':<12} | {'Mean MRED':<12} | {'Max MRED (Worst)':<16}")
    print("-" * 60)
    
    for gs in group_sizes_to_test:
        lfsr_count = hidden_size // gs
        mreds = []
        
        for _ in range(num_trials):
            # 每次循环都不锁死 LFSR 种子，观察硬件纯物理波动
            y_sc = rmsnorm_sc_hardware_simulation(x_real, w_real, eps_real, csr_x_max, bit_len, delay, gs)
            mred = torch.mean(torch.abs(y_golden - y_sc) / (torch.abs(y_golden) + 1e-9)).item() * 100
            mreds.append(mred)
            
        mean_mred = np.mean(mreds)
        max_mred = np.max(mreds)
        
        print(f"{gs:<12} | {lfsr_count:<12} | {mean_mred:>5.2f}%       | {max_mred:>6.2f}%")