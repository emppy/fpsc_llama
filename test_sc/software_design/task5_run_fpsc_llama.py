#                        【 FPSC 终极异构硬件评估报告 】
#★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★★
#Architecture Configuration               | PIQA     | HellaSwag
#---------------------------------------------------------------------------------------------
#FP16 Baseline                            | 0.7481   | 0.6170
#FPSC (Norm+SiLU) 64-bit                  | 0.7078   | 0.6043
#FPSC (Norm+SiLU) 128-bit                 | 0.7165   | 0.6113
#FPSC (Full SFU) 64-bit                   | 0.7035   | 0.6045
#FPSC (Full SFU) 128-bit                  | 0.7144   | 0.6125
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
from scipy.stats import qmc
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
# 1. 硬件发生器 (完全支持高维张量广播)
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

    def generate(self, prob_tensor):
        flat_prob = prob_tensor.view(-1, self.hidden)
        batch_size = flat_prob.shape[0]
        bitstream = torch.zeros((self.seq_len, batch_size, self.hidden), dtype=torch.int8, device=self.device)
        threshold = (flat_prob * 65535).int()

        for t in range(self.seq_len):
            lsb = self.state & 1
            self.state = self.state >> 1
            self.state = torch.where(lsb == 1, self.state ^ self.mask, self.state)
            expanded = self.state.repeat_interleave(self.group_size)[:self.hidden]
            permuted = expanded ^ self.xor_mask
            bitstream[t] = (threshold > permuted).to(torch.int8)
        return bitstream.view(self.seq_len, *prob_tensor.shape)

class HardwareSobol:
    def __init__(self, seq_len, device):
        self.seq_len = seq_len
        self.device = device
        sampler = qmc.Sobol(d=1, scramble=False)
        sobol_seq = sampler.random_base2(m=int(np.ceil(np.log2(seq_len))))[:seq_len]
        self.sobol_vals = torch.tensor(sobol_seq, dtype=torch.float32, device=device).squeeze()

    def generate(self, prob_tensor):
        expanded = self.sobol_vals.view(-1, *([1] * prob_tensor.dim()))
        return (prob_tensor.unsqueeze(0) > expanded).to(torch.int8)

class HardwarePWM:
    def __init__(self, seq_len, device):
        self.seq_len = seq_len
        self.device = device
        self.counter = torch.arange(seq_len, device=device)

    def generate(self, prob_tensor):
        threshold = torch.round(prob_tensor * self.seq_len).int()
        expanded_counter = self.counter.view(-1, *([1] * prob_tensor.dim()))
        return (expanded_counter < threshold.unsqueeze(0)).to(torch.int8)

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
    def __init__(self, norm_layer, bit_len, bp_dict, device):
        super().__init__()
        self.weight = nn.Parameter(norm_layer.weight.data.clone())
        self.eps = getattr(norm_layer, "variance_epsilon", getattr(norm_layer, "eps", 1e-6))
        self.bit_len = bit_len
        self.c = bp_dict["rms_c"]
        self.scale = bp_dict["rms_scale"]
        self.hw_device = device

    def forward(self, x):
        x_fp32 = x.to(torch.float32)
        
        # 🚨 【核心修复】：动态寻找大模型 Outlier 特征，动态分配 x_max，告别 8.0 暴力截断！
        # 硬件等效：优先编码器(Priority Encoder) 寻找最高非零位
        power = torch.ceil(torch.log2(x_fp32.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-5)))
        x_max = 2.0 ** power
        x_norm = torch.abs(x_fp32) / x_max  # 安全无损地缩放至 [0, 1] 之间
        
        lfsr = HardwareLFSR(self.bit_len + DELAY, x.shape[-1], self.hw_device)
        bits_x = lfsr.generate(x_norm)
        sq_bits = bits_x[DELAY:] & bits_x[:-DELAY]
        
        v = sq_bits.float().mean(dim=0).mean(dim=-1, keepdim=True) * (x_max**2) + self.eps

        m_v, e_v = torch.frexp(v)
        is_odd = (e_v % 2 != 0)
        e_adj = e_v + is_odd.int()
        m_adj = m_v * (0.5 ** is_odd.int())
        m_int8 = torch.clamp(torch.round(m_adj * 255.0) / 255.0, HW_VAR_MIN_FIT, 1.0)

        sobol = HardwareSobol(self.bit_len, self.hw_device)
        p_bits = sobol.generate(m_int8)
        k_sel = sum([torch.roll(p_bits, i, 0) for i in range(BP_DEGREE)]).long()
        bp_out = self.c[k_sel].mean(dim=0)

        m_x, e_x = torch.frexp(x_fp32)
        s_x = torch.sign(m_x)
        bits_mx = sobol.generate(torch.abs(m_x))
        pwm = HardwarePWM(self.bit_len, self.hw_device)
        bits_bp = pwm.generate(bp_out)
        
        m_y = (bits_mx & bits_bp).float().mean(dim=0)
        y_out = s_x * (m_y * self.scale) * (2.0 ** (e_x - e_adj // 2)) * self.weight
        return y_out.to(x.dtype)

class SCSiLU_Wrapper(nn.Module):
    def __init__(self, bit_len, bp_dict, device):
        super().__init__()
        self.bit_len = bit_len
        self.c = bp_dict["silu_c"]
        self.hw_device = device
        self.hw_clamp = 8.0

    def forward(self, x):
        x_fp32 = x.to(torch.float32)
        # 注意：SiLU 这里截断到 8.0 是绝对安全的，因为 Sigmoid(8) 已经饱和为 0.9996，
        # 且 FP16 的 e_x 完美接管了指数放大，不会丢失 SiLU(x) 在 x>8 时的线性大值。
        x_clamped = torch.clamp(x_fp32, -self.hw_clamp, self.hw_clamp)
        t_prob = (x_clamped + self.hw_clamp) / (2 * self.hw_clamp)
        
        sobol = HardwareSobol(self.bit_len, self.hw_device)
        p_bits = sobol.generate(t_prob)
        k_sel = sum([torch.roll(p_bits, i, 0) for i in range(BP_DEGREE)]).long()
        bp_out = self.c[k_sel].mean(dim=0)

        m_x, e_x = torch.frexp(x_fp32)
        bits_mx = sobol.generate(torch.abs(m_x))
        pwm = HardwarePWM(self.bit_len, self.hw_device)
        bits_bp = pwm.generate(bp_out)
        
        m_y = (bits_mx & bits_bp).float().mean(dim=0)
        y_out = torch.sign(m_x) * m_y * (2.0 ** e_x)
        return y_out.to(x.dtype)

def fpsc_softmax(input_tensor, bit_len, bp_dict, device, dim=-1):
    x_fp32 = input_tensor.to(torch.float32)
    x_max = torch.max(x_fp32, dim=dim, keepdim=True)[0]
    x_norm = x_fp32 - x_max
    y = x_norm / np.log(2.0)
    I = torch.floor(y)
    F = y - I
    
    sobol = HardwareSobol(bit_len, device)
    pwm = HardwarePWM(bit_len, device)

    bits_F = sobol.generate(F)
    k_sel_F = sum([torch.roll(bits_F, i, 0) for i in range(BP_DEGREE)]).long()
    M_exp = bp_dict["exp_c"][k_sel_F].mean(dim=0)
    
    exp_val = M_exp * (2.0 ** (I + 1))
    S = torch.sum(exp_val, dim=dim, keepdim=True)
    M_S, E_S = torch.frexp(S)
    t_S = (M_S - 0.5) * 2.0
    
    bits_S = sobol.generate(t_S)
    k_sel_S = sum([torch.roll(bits_S, i, 0) for i in range(BP_DEGREE)]).long()
    M_invS = bp_dict["inv_c"][k_sel_S].mean(dim=0)
    
    bits_mx = sobol.generate(M_exp)
    bits_bp = pwm.generate(M_invS)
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
                out = fpsc_softmax(input, self.bit_len, self.bp_dict, self.hw_device, dim=dim)
                return out.to(dtype if dtype else input.dtype)
            return orig_softmax(input, dim=dim, dtype=dtype)
        
        torch.nn.functional.softmax = fpsc_softmax_local
        try: 
            res = super().forward(*args, **kwargs)
        finally: 
            torch.nn.functional.softmax = orig_softmax 
        return res

def inject_fpsc_architecture(model, bit_len, use_sc_soft, bp_dict, device):
    def _replace(mod, prefix=""):
        for name, child in mod.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            if "lm_head" in full_name: continue
            
            if child.__class__.__name__ in ["LlamaRMSNorm", "Qwen2RMSNorm"]:
                setattr(mod, name, SCRMSNorm_Wrapper(child, bit_len, bp_dict, device).to(device))
            elif isinstance(child, nn.SiLU):
                setattr(mod, name, SCSiLU_Wrapper(bit_len, bp_dict, device).to(device))
            elif isinstance(child, LlamaAttention) and use_sc_soft:
                new_attn = SCDecoupledAttention(model.config, child.layer_idx, bit_len, bp_dict, device).to(device).to(model.dtype)
                new_attn.load_state_dict(child.state_dict(), strict=False)
                setattr(mod, name, new_attn)
            else: 
                _replace(child, full_name)
    _replace(model)

# ============================================================
# 4. 执行管线
# ============================================================
def run_single_evaluation(config, gpu_id, model_path, test_limit, out_dict):
    device = f"cuda:{gpu_id}"
    print(f"\n[{device}] 🚀 启动任务: {config['name']}")
    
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
        print(f"[{device}] 注入 FPSC 算子 (bit={config['cycles']}, Softmax={config['sc_soft']})...")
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
    test_limit = 100
    
    test_configs = [
        {"name": "FP16 Baseline", "gpu": 1, "sc_ns": False, "sc_soft": False, "cycles": 0},
        {"name": "FPSC (Norm+SiLU) 64-bit", "gpu": 3, "sc_ns": True, "sc_soft": False, "cycles": 64},
        {"name": "FPSC (Norm+SiLU) 128-bit", "gpu": 5, "sc_ns": True, "sc_soft": False, "cycles": 128},
        {"name": "FPSC (Full SFU) 64-bit", "gpu": 6, "sc_ns": True, "sc_soft": True, "cycles": 64},
        {"name": "FPSC (Full SFU) 128-bit", "gpu": 7, "sc_ns": True, "sc_soft": True, "cycles": 128},
    ]
    
    print("[*] 启动 FPSC 异构物理管线终极评估集群...")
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
    print(" "*25 + "【 FPSC 终极异构硬件评估报告 】")
    print("★"*100)
    print(f"{'Architecture Configuration':<40} | {'GPU':<4} | {'PIQA':<8} | {'HellaSwag':<8}")
    print("-" * 100)
    for config in test_configs:
        name = config["name"]
        if name in final_results:
            print(f"{name:<40} | {config['gpu']:<4} | {final_results[name]['PIQA']:.4f}   | {final_results[name]['HellaSwag']:.4f}")
    print("-" * 100)
