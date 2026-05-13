import torch
import numpy as np
from scipy.stats import qmc
from math import comb

# =====================================================================
# Configuration & Hardware Definitions
# =====================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

BP_DEGREE = 8
HW_VAR_MIN_FIT = 0.25   
HW_VAR_MAX = 16.0       

# 1. Analytical BP Coeffs (Hardware Dead-Zone Plateau)
def generate_analytical_plateau_coeffs(degree, x_min):
    y_max_val = 1.0 / np.sqrt(x_min) 
    coeffs = np.zeros(degree + 1)
    for v in range(degree + 1):
        p_clamped = max(v / degree, x_min)
        coeffs[v] = (1.0 / np.sqrt(p_clamped)) / y_max_val
    return torch.tensor(coeffs, dtype=torch.float32, device=device), y_max_val

bp_coeffs_8th, bp_y_max_scale = generate_analytical_plateau_coeffs(BP_DEGREE, HW_VAR_MIN_FIT)

# 2. Hardware SC Generators (Parallel Independent LFSRs & Sobol)
class HardwareLFSR:
    def __init__(self, sequence_length, tensor_shape, device='cpu'):
        self.seq_len = sequence_length
        self.shape = tensor_shape
        self.device = device
        # Independent seeds to prevent spatial correlation across 4096 lanes
        self.state = torch.randint(1, 65535, size=tensor_shape, dtype=torch.int32, device=device)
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
# Main Hardware SC Pipeline
# =====================================================================
def rmsnorm_sc_hardware_simulation(x, weight, eps, x_max_fixed, bit_length=64, delay_cycles=8):
    shape = x.shape
    x_norm = torch.clamp(torch.abs(x) / x_max_fixed, 0.0, 1.0)
    
    # Phase 1: LFSR Delay-Line Squarer
    lfsr = HardwareLFSR(sequence_length=bit_length + delay_cycles, tensor_shape=shape, device=device)
    raw_bits = lfsr.generate_bitstream(x_norm)
    squared_stream = raw_bits[delay_cycles:] & raw_bits[:-delay_cycles]
    
    # Phase 2: Global Spatial-Temporal Adder Tree (Variance Calculation)
    ms_prob = squared_stream.to(torch.float32).mean(dim=(0, -1), keepdim=True)
    ms_val_fp = ms_prob * (x_max_fixed ** 2)
    v_norm = (ms_val_fp + eps) / HW_VAR_MAX
    
    # Phase 3: Hardware Dynamic Shifting (LZD Logic)
    k = torch.clamp(torch.floor(-0.5 * torch.log2(v_norm + 1e-9)), min=0.0, max=5.0)
    v_norm_shifted = v_norm * (4.0 ** k)
    
    # Phase 4: UINT8 Hardware Truncation (8-bit intermediate storage)
    uint8_levels = 255.0
    v_norm_uint8 = torch.round(v_norm_shifted * uint8_levels) / uint8_levels
    v_norm_clipped = torch.clamp(v_norm_uint8, min=HW_VAR_MIN_FIT, max=1.0)
    
    # Phase 5: Sobol SC Generation & Bernstein Polynomial MUX Tree
    sobol = HardwareSobol(sequence_length=bit_length, device=device)
    p_bits = sobol.generate_bitstream(v_norm_clipped)
    p_val = p_bits.float().mean(dim=0)
    bp_out = eval_bp_logic(p_val, bp_coeffs_8th)
    
    # Phase 6: Output Compensation & Rescale
    inv_sqrt = (bp_out * bp_y_max_scale) * (2.0 ** k) / np.sqrt(HW_VAR_MAX)
    
    return x * inv_sqrt * weight

# =====================================================================
# Verification Execution
# =====================================================================
if __name__ == "__main__":
    hidden_size = 4096 
    bit_len = 64
    delay = 8

    # Format: (Layer Profile Name, Mean, StdDev, Layer-wise CSR x_max_fixed)
    profiles = [
        ("Shallow Layer (Var~0.04)", 0.01, 0.2, 2.0),  
        ("Middle Layer  (Var~0.36)", 0.05, 0.6, 4.0),  
        ("Deep Layer    (Var~6.25)", -0.02, 2.5, 16.0), 
    ]

    print(f"--- Analytical Plateau Coeffs (Hardware MUX Weights) ---")
    print(np.round(bp_coeffs_8th.cpu().numpy(), 4))
    print(f"\n--- Starting Layer-wise Hardware Emulation (Bits: {bit_len}) ---")

    for name, m, s, layer_x_max in profiles:
        torch.manual_seed(42)
        x = torch.randn(hidden_size, device=device) * s + m
        w = torch.ones(hidden_size, device=device)
        eps = 1e-5
        
        # Golden FP16 calculation
        var_fp16 = x.to(torch.float16).pow(2).mean(-1, keepdim=True)
        y_golden = x.to(torch.float16) * torch.rsqrt(var_fp16 + eps)
        
        # SC Emulation
        y_sc = rmsnorm_sc_hardware_simulation(x, w, eps, x_max_fixed=layer_x_max, bit_length=bit_len, delay_cycles=delay)
        
        # Metrics
        mae = torch.mean(torch.abs(y_golden.to(torch.float32) - y_sc)).item()
        mred = torch.mean(torch.abs(y_golden.to(torch.float32) - y_sc) / (torch.abs(y_golden) + 1e-9)).item()
        
        print(f"\n{name} [Input CSR Max: {layer_x_max}]:")
        print(f"  MAE : {mae:.4f}")
        print(f"  MRED: {mred*100:.2f}%")