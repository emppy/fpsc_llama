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
        
        # 128 channels share 1 LFSR seed to save hardware area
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
# Pipeline 1: Pure Mathematical BP (No SC Noise, No Truncation)
# =====================================================================
def rmsnorm_pure_bp_math(x, weight, eps):
    """ Isolates the mathematical approximation error of the BP itself. """
    # Use exact floating point variance
    var_fp = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    v_norm = (var_fp + eps) / HW_VAR_MAX
    
    # Exact floating point LZD shifting
    k = torch.clamp(torch.floor(-0.5 * torch.log2(v_norm + 1e-9)), min=0.0, max=5.0)
    v_norm_shifted = v_norm * (4.0 ** k)
    v_norm_clipped = torch.clamp(v_norm_shifted, min=HW_VAR_MIN_FIT, max=1.0)
    
    # Evaluate BP continuously (No bits)
    bp_out = eval_bp_logic(v_norm_clipped, bp_coeffs_8th)
    inv_sqrt = (bp_out * bp_y_max_scale) * (2.0 ** k) / np.sqrt(HW_VAR_MAX)
    
    return x * inv_sqrt * weight


# =====================================================================
# Pipeline 2: Full Hardware SC Simulation
# =====================================================================
def rmsnorm_sc_hardware_simulation(x, weight, eps, x_max_fixed, bit_length=64, delay_cycles=8, group_size=128):
    shape = x.shape
    x_norm = torch.clamp(torch.abs(x) / x_max_fixed, 0.0, 1.0)
    
    lfsr = HardwareLFSR(sequence_length=bit_length + delay_cycles, tensor_shape=shape, group_size=group_size, device=device)
    raw_bits = lfsr.generate_bitstream(x_norm)
    squared_stream = raw_bits[delay_cycles:] & raw_bits[:-delay_cycles]
    
    ms_prob = squared_stream.to(torch.float32).mean(dim=(0, -1), keepdim=True)
    ms_val_fp = ms_prob * (x_max_fixed ** 2)
    v_norm = (ms_val_fp + eps) / HW_VAR_MAX
    
    k = torch.clamp(torch.floor(-0.5 * torch.log2(v_norm + 1e-9)), min=0.0, max=5.0)
    v_norm_shifted = v_norm * (4.0 ** k)
    
    uint8_levels = 255.0
    v_norm_uint8 = torch.round(v_norm_shifted * uint8_levels) / uint8_levels
    v_norm_clipped = torch.clamp(v_norm_uint8, min=HW_VAR_MIN_FIT, max=1.0)
    
    sobol = HardwareSobol(sequence_length=bit_length, device=device)
    p_bits = sobol.generate_bitstream(v_norm_clipped)
    p_val = p_bits.float().mean(dim=0)
    
    bp_out = eval_bp_logic(p_val, bp_coeffs_8th)
    inv_sqrt = (bp_out * bp_y_max_scale) * (2.0 ** k) / np.sqrt(HW_VAR_MAX)
    
    return x * inv_sqrt * weight


# =====================================================================
# Execution & Triple Baseline Comparison
# =====================================================================
if __name__ == "__main__":
    hidden_size = 4096 
    bit_len = 64
    delay = 8
    group_size = 128

    profiles = [
        ("Shallow Layer (Var~0.04)", 0.01, 0.2, 2.0),  
        ("Middle Layer  (Var~0.36)", 0.05, 0.6, 4.0),  
        ("Deep Layer    (Var~6.25)", -0.02, 2.5, 16.0), 
    ]

    print(f"--- Starting Triple Baseline Verification (SC Bits: {bit_len}, LFSR Bank: {group_size}) ---\n")

    for name, m, s, layer_x_max in profiles:
        torch.manual_seed(42)
        x = torch.randn(hidden_size, device=device) * s + m
        w = torch.ones(hidden_size, device=device)
        eps = 1e-5
        
        # 1. Golden FP16 calculation
        var_fp16 = x.to(torch.float16).pow(2).mean(-1, keepdim=True)
        y_golden = x.to(torch.float16) * torch.rsqrt(var_fp16 + eps)
        
        # 2. Pure BP Polynomial Math (No HW Noise)
        y_pure_bp = rmsnorm_pure_bp_math(x, w, eps)
        
        # 3. Full Hardware SC Simulation
        y_sc = rmsnorm_sc_hardware_simulation(x, w, eps, x_max_fixed=layer_x_max, bit_length=bit_len, delay_cycles=delay, group_size=group_size)
        
        # Calculate Metrics
        mae_bp = torch.mean(torch.abs(y_golden.to(torch.float32) - y_pure_bp)).item()
        mred_bp = torch.mean(torch.abs(y_golden.to(torch.float32) - y_pure_bp) / (torch.abs(y_golden) + 1e-9)).item()

        mae_sc = torch.mean(torch.abs(y_golden.to(torch.float32) - y_sc)).item()
        mred_sc = torch.mean(torch.abs(y_golden.to(torch.float32) - y_sc) / (torch.abs(y_golden) + 1e-9)).item()
        
        print(f"[{name} - Input CSR Max: {layer_x_max}]")
        print(f"  [Pure BP Math] MAE: {mae_bp:.6f} | MRED: {mred_bp*100:.4f}%")
        print(f"  [SC Hardware ] MAE: {mae_sc:.6f} | MRED: {mred_sc*100:.4f}%\n")