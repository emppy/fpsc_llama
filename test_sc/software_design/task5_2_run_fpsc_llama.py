#★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
#                    【 FPSC 物理等效级 (RTL-Synthesizable) 评估报告 】
#★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
#Architecture Configuration               | GPU  | PIQA     | HellaSwag
#----------------------------------------------------------------------------------------------------
#FP16 Baseline                            | 1    | 0.7481   | 0.6170
#FPSC (Norm+SiLU) 64-bit                  | 3    | 0.6931   | 0.6048
#FPSC (Norm+SiLU) 128-bit                 | 5    | 0.7138   | 0.6132
#FPSC (Full SFU) 64-bit                   | 6    | 0.6910   | 0.6061
#FPSC (Full SFU) 128-bit                  | 7    | 0.7171   | 0.6148
#----------------------------------------------------------------------------------------------------


import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import LlamaAttention
import lm_eval
from lm_eval.models.huggingface import HFLM
from scipy.optimize import minimize
from math import comb
import multiprocessing as mp
import time
import gc
import warnings
warnings.filterwarnings('ignore')

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# ============================================================
# 全局物理常量
# ============================================================
BP_DEGREE = 8
HW_VAR_MIN_FIT = 0.25
GROUP_SIZE = 128
DELAY = 8

# ============================================================
# 1. 硬件发生器 (完全重构：RTL 可综合级别)
# ============================================================
class HardwareLFSR:
    def __init__(self, seq_len, shape_dim, device, group_size=128):
        self.seq_len = seq_len
        self.group_size = group_size
        self.hidden = shape_dim
        self.device = device
        num_groups = max(1, self.hidden // group_size)
        self.state = torch.randint(1, 65535, (num_groups,), dtype=torch.int32, device=device)
        self.mask = 0xB400
        self.xor_mask = (torch.arange(self.hidden, device=device) * 2654435761 % 65535).int()

    def generate(self, threshold_int8):
        # 优化显存：直接放大阈值并利用原生广播
        threshold_16 = threshold_int8.int() * 257 
        bitstream = torch.zeros((self.seq_len, *threshold_16.shape), dtype=torch.int8, device=self.device)

        for t in range(self.seq_len):
            lsb = self.state & 1
            self.state = self.state >> 1
            self.state = torch.where(lsb == 1, self.state ^ self.mask, self.state)
            expanded = self.state.repeat_interleave(self.group_size)[:self.hidden]
            permuted = expanded ^ self.xor_mask
            
            # 原生自动广播 (Broadcasting) 安全高效
            bitstream[t] = (threshold_16 > permuted).to(torch.int8)
            
        return bitstream

class TrueHardwareSobol:
    def __init__(self, seq_len, device):
        self.seq_len = seq_len
        self.device = device
        
        # 硬件 ROM: 1D Sobol Direction Vectors
        dir_vec_rom = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int32, device=device)
        
        # 硬件行为模拟: Count Trailing Zeros (CTZ) 模拟 Gray Code
        seq = torch.zeros(seq_len, dtype=torch.int32, device=device)
        current_val = 0
        for i in range(1, seq_len):
            ctz = (i ^ (i - 1)).bit_length() - 1 
            current_val ^= dir_vec_rom[ctz]
            seq[i] = current_val
            
        self.sobol_seq = seq

    def generate(self, threshold_int8):
        # 纯整数比较门 (Integer Comparator)
        expanded = self.sobol_seq.view(-1, *([1] * threshold_int8.dim()))
        return (threshold_int8.unsqueeze(0) > expanded).to(torch.int8)

class ScrambledHardwarePWM:
    def __init__(self, seq_len, device):
        self.seq_len = seq_len
        self.device = device
        self.base_counter = torch.arange(seq_len, dtype=torch.int32, device=device)
        self.scale = 256 // seq_len

    def generate(self, threshold_int8, layer_idx, hidden_dim):
        # 硬件连线: 通道与层数的 Hash ID 作为相位加扰
        spatial_hash = ((torch.arange(hidden_dim, dtype=torch.int32, device=self.device) * 1009 + layer_idx * 997) % self.seq_len)
        shape = [1] * threshold_int8.dim()
        shape[-1] = hidden_dim
        spatial_hash = spatial_hash.view(*shape)

        expanded_counter = self.base_counter.view(-1, *([1] * threshold_int8.dim()))
        scrambled_counter = (expanded_counter + spatial_hash.unsqueeze(0)) % self.seq_len
        scaled_counter = scrambled_counter * self.scale
        return (scaled_counter < threshold_int8.unsqueeze(0)).to(torch.int8)

def dff_shift_register_taps(p_bits_seq, degree):
    # 纯硬件 D-Flip Flop 移位寄存器抽头
    seq_len = p_bits_seq.shape[0]
    device = p_bits_seq.device
    reset_state = torch.zeros(degree, *p_bits_seq.shape[1:], dtype=torch.int8, device=device)
    causal_stream = torch.cat([reset_state, p_bits_seq], dim=0)
    
    taps = []
    # 🚨 【核心修复点】: 只取 degree 个抽头！绝对不能 +1 越界！
    for i in range(degree):
        taps.append(causal_stream[degree - i : degree - i + seq_len])
    return torch.stack(taps, dim=0)

# ============================================================
# 2. BP 离线拟合表
# ============================================================
def get_bp_coeffs(device):
    y_max = 1.0 / np.sqrt(HW_VAR_MIN_FIT)
    rmsnorm_c = [ (1.0 / np.sqrt(max(v/BP_DEGREE, HW_VAR_MIN_FIT))) / y_max for v in range(BP_DEGREE + 1) ]
    
    x_t = np.linspace(-8, 8, 200)
    y_t = 1 / (1 + np.exp(-x_t))
    t_t = (x_t + 8) / 16
    def loss_silu(b): return np.mean((sum([b[k]*comb(BP_DEGREE,k)*(t_t**k)*((1-t_t)**(BP_DEGREE-k)) for k in range(BP_DEGREE+1)]) - y_t)**2)
    silu_c = minimize(loss_silu, np.ones(BP_DEGREE+1)*0.5, bounds=[(0,1)]*(BP_DEGREE+1)).x
    
    x_f = np.linspace(0, 1, 200)
    y_f = (2**x_f) / 2.0
    def loss_exp(b): return np.mean((sum([b[k]*comb(BP_DEGREE,k)*(x_f**k)*((1-x_f)**(BP_DEGREE-k)) for k in range(BP_DEGREE+1)]) - y_f)**2)
    exp_c = minimize(loss_exp, np.ones(BP_DEGREE+1)*0.75, bounds=[(0,1)]*(BP_DEGREE+1)).x
    
    real_ms = x_f / 2.0 + 0.5
    y_inv = (1.0 / real_ms) / 2.0
    def loss_inv(b): return np.mean((sum([b[k]*comb(BP_DEGREE,k)*(x_f**k)*((1-x_f)**(BP_DEGREE-k)) for k in range(BP_DEGREE+1)]) - y_inv)**2)
    inv_c = minimize(loss_inv, np.ones(BP_DEGREE+1)*0.75, bounds=[(0,1)]*(BP_DEGREE+1)).x

    return {
        "rms_c": torch.tensor(rmsnorm_c, dtype=torch.float32, device=device),
        "rms_scale": y_max,
        "silu_c": torch.tensor(silu_c, dtype=torch.float32, device=device),
        "exp_c": torch.tensor(exp_c, dtype=torch.float32, device=device),
        "inv_c": torch.tensor(inv_c, dtype=torch.float32, device=device)
    }

# ============================================================
# 3. FPSC 算子层 & 拦截包装器
# ============================================================
class SCRMSNorm_Wrapper(nn.Module):
    def __init__(self, norm_layer, layer_idx, bit_len, bp_dict, device):
        super().__init__()
        self.weight = nn.Parameter(norm_layer.weight.data.clone())
        self.eps = getattr(norm_layer, "variance_epsilon", getattr(norm_layer, "eps", 1e-6))
        self.layer_idx = layer_idx
        self.bit_len = bit_len
        self.c = bp_dict["rms_c"]
        self.scale = bp_dict["rms_scale"]
        self.hw_device = device

    def forward(self, x):
        x_fp32 = x.to(torch.float32)
        
        # 硬件等效: LZD 提取指数，作为归一化因子
        power = torch.ceil(torch.log2(x_fp32.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5)))
        x_max = 2.0 ** power
        x_norm = torch.abs(x_fp32) / x_max  
        
        # 物理屏障: 强转 INT8
        x_norm_int8 = torch.round(x_norm * 255.0).clamp(0, 255).to(torch.int32)
        
        lfsr = HardwareLFSR(self.bit_len + DELAY, x.shape[-1], self.hw_device)
        bits_x = lfsr.generate(x_norm_int8)
        sq_bits = bits_x[DELAY:] & bits_x[:-DELAY]
        
        v = sq_bits.float().mean(dim=0).mean(dim=-1, keepdim=True) * (x_max**2) + self.eps

        m_v, e_v = torch.frexp(v)
        is_odd = (e_v % 2 != 0)
        e_adj = e_v + is_odd.int()
        m_adj = m_v * (0.5 ** is_odd.int())
        m_int8 = torch.round(m_adj * 255.0).clamp(0, 255).to(torch.int32)

        sobol = TrueHardwareSobol(self.bit_len, self.hw_device)
        p_bits = sobol.generate(m_int8)
        
        # 硬件等效: DFF 移位与加法树
        taps = dff_shift_register_taps(p_bits, BP_DEGREE)
        k_sel = taps.sum(dim=0).long()
        bp_out = self.c[k_sel].mean(dim=0)
        
        bp_out_int8 = torch.round(bp_out * 255.0).clamp(0, 255).to(torch.int32)

        m_x, e_x = torch.frexp(x_fp32)
        s_x = torch.sign(m_x)
        m_x_int8 = torch.round(torch.abs(m_x) * 255.0).clamp(0, 255).to(torch.int32)
        
        bits_mx = sobol.generate(m_x_int8)
        pwm = ScrambledHardwarePWM(self.bit_len, self.hw_device)
        bits_bp = pwm.generate(bp_out_int8, self.layer_idx, x_fp32.shape[-1])
        
        m_y = (bits_mx & bits_bp).float().mean(dim=0)
        y_out = s_x * (m_y * self.scale) * (2.0 ** (e_x - e_adj // 2)) * self.weight
        return y_out.to(x.dtype)

class SCSiLU_Wrapper(nn.Module):
    def __init__(self, layer_idx, bit_len, bp_dict, device):
        super().__init__()
        self.layer_idx = layer_idx
        self.bit_len = bit_len
        self.c = bp_dict["silu_c"]
        self.hw_device = device
        self.hw_clamp = 8.0

    def forward(self, x):
        x_fp32 = x.to(torch.float32)
        x_clamped = torch.clamp(x_fp32, -self.hw_clamp, self.hw_clamp)
        t_prob = (x_clamped + self.hw_clamp) / (2 * self.hw_clamp)
        
        # 物理屏障: INT8
        t_prob_int8 = torch.round(t_prob * 255.0).clamp(0, 255).to(torch.int32)
        
        sobol = TrueHardwareSobol(self.bit_len, self.hw_device)
        p_bits = sobol.generate(t_prob_int8)
        
        taps = dff_shift_register_taps(p_bits, BP_DEGREE)
        k_sel = taps.sum(dim=0).long()
        bp_out = self.c[k_sel].mean(dim=0)
        
        bp_out_int8 = torch.round(bp_out * 255.0).clamp(0, 255).to(torch.int32)

        m_x, e_x = torch.frexp(x_fp32)
        m_x_int8 = torch.round(torch.abs(m_x) * 255.0).clamp(0, 255).to(torch.int32)
        
        bits_mx = sobol.generate(m_x_int8)
        pwm = ScrambledHardwarePWM(self.bit_len, self.hw_device)
        bits_bp = pwm.generate(bp_out_int8, self.layer_idx, x_fp32.shape[-1])
        
        m_y = (bits_mx & bits_bp).float().mean(dim=0)
        y_out = torch.sign(m_x) * m_y * (2.0 ** e_x)
        return y_out.to(x.dtype)

def fpsc_softmax(input_tensor, layer_idx, bit_len, bp_dict, device, dim=-1):
    x_fp32 = input_tensor.to(torch.float32)
    x_max = torch.max(x_fp32, dim=dim, keepdim=True)[0]
    x_norm = x_fp32 - x_max
    y = x_norm / np.log(2.0)
    I = torch.floor(y)
    F = y - I
    
    F_int8 = torch.round(F * 255.0).clamp(0, 255).to(torch.int32)
    
    sobol = TrueHardwareSobol(bit_len, device)
    pwm = ScrambledHardwarePWM(bit_len, device)

    bits_F = sobol.generate(F_int8)
    taps_F = dff_shift_register_taps(bits_F, BP_DEGREE)
    k_sel_F = taps_F.sum(dim=0).long()
    M_exp = bp_dict["exp_c"][k_sel_F].mean(dim=0)
    
    exp_val = M_exp * (2.0 ** (I + 1))
    S = torch.sum(exp_val, dim=dim, keepdim=True)
    M_S, E_S = torch.frexp(S)
    t_S = (M_S - 0.5) * 2.0
    
    t_S_int8 = torch.round(t_S * 255.0).clamp(0, 255).to(torch.int32)
    
    bits_S = sobol.generate(t_S_int8)
    taps_S = dff_shift_register_taps(bits_S, BP_DEGREE)
    k_sel_S = taps_S.sum(dim=0).long()
    M_invS = bp_dict["inv_c"][k_sel_S].mean(dim=0)
    
    M_exp_int8 = torch.round(M_exp * 255.0).clamp(0, 255).to(torch.int32)
    M_invS_int8 = torch.round(M_invS * 255.0).clamp(0, 255).to(torch.int32)
    
    bits_mx = sobol.generate(M_exp_int8)
    bits_bp = pwm.generate(M_invS_int8, layer_idx, input_tensor.shape[-1])
    M_res = (bits_mx & bits_bp).float().mean(dim=0)
    
    y_out = M_res * (2.0 ** (I - E_S + 2))
    return y_out

class SCDecoupledAttention(LlamaAttention):
    def __init__(self, config, layer_idx, bit_len, bp_dict, device):
        super().__init__(config, layer_idx)
        self.bit_len = bit_len
        self.bp_dict = bp_dict
        self.hw_device = device
        
    def forward(self, *args, **kwargs):
        orig_softmax = torch.nn.functional.softmax
        
        def fpsc_softmax_local(input, dim=None, _stacklevel=3, dtype=None):
            if input.dim() == 4:
                out = fpsc_softmax(input, self.layer_idx, self.bit_len, self.bp_dict, self.hw_device, dim=dim)
                return out.to(dtype if dtype else input.dtype)
            return orig_softmax(input, dim=dim, dtype=dtype)
        
        torch.nn.functional.softmax = fpsc_softmax_local
        try: 
            res = super().forward(*args, **kwargs)
        finally: 
            torch.nn.functional.softmax = orig_softmax 
        return res

def inject_fpsc_architecture(model, bit_len, use_sc_soft, bp_dict, device):
    layer_counters = {'norm': 0, 'silu': 0, 'attn': 0}
    def _replace(mod, prefix=""):
        for name, child in mod.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if "lm_head" in full_name: continue
            
            if child.__class__.__name__ in ["LlamaRMSNorm", "Qwen2RMSNorm"]:
                setattr(mod, name, SCRMSNorm_Wrapper(child, layer_counters['norm'], bit_len, bp_dict, device).to(device))
                layer_counters['norm'] += 1
            elif isinstance(child, nn.SiLU):
                setattr(mod, name, SCSiLU_Wrapper(layer_counters['silu'], bit_len, bp_dict, device).to(device))
                layer_counters['silu'] += 1
            elif isinstance(child, LlamaAttention) and use_sc_soft:
                new_attn = SCDecoupledAttention(model.config, child.layer_idx, bit_len, bp_dict, device).to(device).to(model.dtype)
                new_attn.load_state_dict(child.state_dict(), strict=False)
                setattr(mod, name, new_attn)
                layer_counters['attn'] += 1
            else: 
                _replace(child, full_name)
    _replace(model)

# ============================================================
# 4. 执行管线
# ============================================================
def run_single_evaluation(config, gpu_id, model_path, test_limit, out_dict):
    device = f"cuda:{gpu_id}"
    print(f"\n[{device}] 🚀 启动物理级仿真任务: {config['name']}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        device_map={"": device}, 
        torch_dtype=torch.float16, 
        local_files_only=True, 
        attn_implementation="eager"
    )

    if config["sc_ns"]:
        bp_dict = get_bp_coeffs(device)
        print(f"[{device}] 注入物理等效级 FPSC 算子...")
        inject_fpsc_architecture(model, config["cycles"], config["sc_soft"], bp_dict, device)
        
    lm_eval_model = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    
    results = lm_eval.simple_evaluate(model=lm_eval_model, tasks=["piqa", "hellaswag"], limit=test_limit, batch_size=1)
    
    piqa_score = results['results']['piqa'].get('acc,none', 0.0)
    hs_score = results['results']['hellaswag'].get('acc_norm,none', 0.0)
    
    del lm_eval_model, model
    torch.cuda.empty_cache()
    gc.collect()
    
    result_msg = f"[{device}] ✅ 任务完成: {config['name']} | PIQA: {piqa_score:.4f} | HellaSwag: {hs_score:.4f}"
    print("\n" + "🚀"*40)
    print(result_msg)
    print("🚀"*40 + "\n")
        
    out_dict[config['name']] = {'PIQA': piqa_score, 'HellaSwag': hs_score}

# ============================================================
# 调度中心
# ============================================================
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    
    model_path = "/home/junyang/file/myscripts/llama_3.2" 
    test_limit = 100 # 探底验证限制
    
    test_configs = [
        {"name": "FP16 Baseline", "gpu": 1, "sc_ns": False, "sc_soft": False, "cycles": 0},
        {"name": "FPSC (Norm+SiLU) 64-bit", "gpu": 3, "sc_ns": True, "sc_soft": False, "cycles": 64},
        {"name": "FPSC (Norm+SiLU) 128-bit", "gpu": 5, "sc_ns": True, "sc_soft": False, "cycles": 128},
        {"name": "FPSC (Full SFU) 64-bit", "gpu": 6, "sc_ns": True, "sc_soft": True, "cycles": 64},
        {"name": "FPSC (Full SFU) 128-bit", "gpu": 7, "sc_ns": True, "sc_soft": True, "cycles": 128},
    ]
    
    print("[*] 启动 RTL 可综合级 - 物理等效评估集群...")
    manager = mp.Manager()
    shared_results = manager.dict()

    processes = []
    for config in test_configs:
        p = mp.Process(target=run_single_evaluation, args=(config, config["gpu"], model_path, test_limit, shared_results))
        processes.append(p)
        p.start()
        time.sleep(8)

    for p in processes: p.join()

    final_results = dict(shared_results)
    
    print("\n" + "★"*100)
    print(" "*20 + "【 FPSC 物理等效级 (RTL-Synthesizable) 评估报告 】")
    print("★"*100)
    print(f"{'Architecture Configuration':<40} | {'GPU':<4} | {'PIQA':<8} | {'HellaSwag':<8}")
    print("-" * 100)
    for config in test_configs:
        name = config["name"]
        if name in final_results:
            print(f"{name:<40} | {config['gpu']:<4} | {final_results[name]['PIQA']:.4f}   | {final_results[name]['HellaSwag']:.4f}")
    print("-" * 100)
