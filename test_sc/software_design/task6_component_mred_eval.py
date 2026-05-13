import argparse
import os
import warnings
from math import comb

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import qmc
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BP_DEGREE = 8
BIT_LENGTH = 64
GROUP_SIZE = 128
DELAY = 8
HW_VAR_MIN_FIT = 0.25


DEFAULT_PROMPTS = [
    "Hardware FP16 stochastic computing is revolutionary.",
    "The integration of stochastic computing in large language models requires careful analysis.",
    "Bernstein polynomial approximation can implement nonlinear functions with compact hardware.",
]


class MetricAccumulator:
    def __init__(self, rel_threshold):
        self.rel_threshold = rel_threshold
        self.abs_sum = 0.0
        self.sq_sum = 0.0
        self.rel_sum = 0.0
        self.max_rel = 0.0
        self.count = 0
        self.rel_count = 0

    def update(self, pred, target):
        pred = pred.detach().float()
        target = target.detach().float()
        diff = torch.abs(pred - target)
        self.abs_sum += diff.sum().item()
        self.sq_sum += torch.square(diff).sum().item()
        self.count += diff.numel()

        mask = torch.abs(target) > self.rel_threshold
        if mask.any():
            rel = diff[mask] / torch.abs(target[mask])
            self.rel_sum += rel.sum().item()
            self.max_rel = max(self.max_rel, rel.max().item())
            self.rel_count += rel.numel()

    def summary(self):
        mae = self.abs_sum / max(self.count, 1)
        rmse = np.sqrt(self.sq_sum / max(self.count, 1))
        mred = 100.0 * self.rel_sum / max(self.rel_count, 1)
        max_mred = 100.0 * self.max_rel
        return mae, rmse, mred, max_mred


class HardwareLFSR:
    def __init__(self, seq_len, hidden_dim, device, group_size=GROUP_SIZE):
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.device = device
        self.group_size = group_size
        num_groups = max(1, int(np.ceil(hidden_dim / group_size)))
        self.state = torch.randint(1, 65535, (num_groups,), dtype=torch.int32, device=device)
        self.mask = 0xB400
        self.xor_mask = (torch.arange(hidden_dim, device=device) * 2654435761 % 65535).int()

    def generate(self, prob_tensor):
        original_shape = prob_tensor.shape
        flat_prob = prob_tensor.reshape(-1, self.hidden_dim)
        threshold = (flat_prob * 65535).int()
        bitstream = torch.zeros(
            (self.seq_len, flat_prob.shape[0], self.hidden_dim),
            dtype=torch.int8,
            device=self.device,
        )

        for t in range(self.seq_len):
            lsb = self.state & 1
            self.state = self.state >> 1
            self.state = torch.where(lsb == 1, self.state ^ self.mask, self.state)
            expanded = self.state.repeat_interleave(self.group_size)[: self.hidden_dim]
            permuted = expanded ^ self.xor_mask
            bitstream[t] = (threshold > permuted).to(torch.int8)

        return bitstream.reshape(self.seq_len, *original_shape)


class HardwareSobol:
    def __init__(self, seq_len, device):
        sampler = qmc.Sobol(d=1, scramble=False)
        sobol_seq = sampler.random_base2(m=int(np.ceil(np.log2(seq_len))))[:seq_len]
        self.values = torch.tensor(sobol_seq, dtype=torch.float32, device=device).squeeze()

    def generate(self, prob_tensor):
        expanded = self.values.view(-1, *([1] * prob_tensor.dim()))
        return (prob_tensor.unsqueeze(0) > expanded).to(torch.int8)


class HardwarePWM:
    def __init__(self, seq_len, device):
        self.seq_len = seq_len
        self.counter = torch.arange(seq_len, device=device)

    def generate(self, prob_tensor):
        threshold = torch.round(prob_tensor * self.seq_len).int()
        expanded = self.counter.view(-1, *([1] * prob_tensor.dim()))
        return (expanded < threshold.unsqueeze(0)).to(torch.int8)


def fit_bp_coeffs(device):
    y_max = 1.0 / np.sqrt(HW_VAR_MIN_FIT)
    rms_coeffs = [
        (1.0 / np.sqrt(max(v / BP_DEGREE, HW_VAR_MIN_FIT))) / y_max
        for v in range(BP_DEGREE + 1)
    ]

    x_sig = np.linspace(-8.0, 8.0, 300)
    y_sig = 1.0 / (1.0 + np.exp(-x_sig))
    t_sig = (x_sig + 8.0) / 16.0

    def loss_sigmoid(betas):
        pred = sum(
            betas[k] * comb(BP_DEGREE, k) * (t_sig**k) * ((1.0 - t_sig) ** (BP_DEGREE - k))
            for k in range(BP_DEGREE + 1)
        )
        return np.mean((pred - y_sig) ** 2)

    sig_coeffs = minimize(
        loss_sigmoid,
        np.ones(BP_DEGREE + 1) * 0.5,
        bounds=[(0.0, 1.0)] * (BP_DEGREE + 1),
    ).x

    t = np.linspace(0.0, 1.0, 300)
    y_exp = (2.0**t) / 2.0

    def loss_exp(betas):
        pred = sum(
            betas[k] * comb(BP_DEGREE, k) * (t**k) * ((1.0 - t) ** (BP_DEGREE - k))
            for k in range(BP_DEGREE + 1)
        )
        return np.mean((pred - y_exp) ** 2)

    exp_coeffs = minimize(
        loss_exp,
        np.ones(BP_DEGREE + 1) * 0.75,
        bounds=[(0.0, 1.0)] * (BP_DEGREE + 1),
    ).x

    mantissa_s = t / 2.0 + 0.5
    y_inv = (1.0 / mantissa_s) / 2.0

    def loss_inv(betas):
        pred = sum(
            betas[k] * comb(BP_DEGREE, k) * (t**k) * ((1.0 - t) ** (BP_DEGREE - k))
            for k in range(BP_DEGREE + 1)
        )
        return np.mean((pred - y_inv) ** 2)

    inv_coeffs = minimize(
        loss_inv,
        np.ones(BP_DEGREE + 1) * 0.75,
        bounds=[(0.0, 1.0)] * (BP_DEGREE + 1),
    ).x

    return {
        "rms": torch.tensor(rms_coeffs, dtype=torch.float32, device=device),
        "rms_scale": y_max,
        "sigmoid": torch.tensor(sig_coeffs, dtype=torch.float32, device=device),
        "exp": torch.tensor(exp_coeffs, dtype=torch.float32, device=device),
        "inv": torch.tensor(inv_coeffs, dtype=torch.float32, device=device),
    }


def bp_from_stream(prob_tensor, coeffs, bit_len, device):
    sobol = HardwareSobol(bit_len, device)
    p_bits = sobol.generate(prob_tensor)
    taps = [torch.roll(p_bits, shifts=i, dims=0) for i in range(BP_DEGREE)]
    k_sel = torch.stack(taps, dim=0).sum(dim=0).long()
    return coeffs[k_sel].mean(dim=0)


def fpsc_rmsnorm(x, weight, eps, coeffs, bit_len, device):
    x = x.float()
    weight = weight.float()
    hidden_dim = x.shape[-1]

    power = torch.ceil(torch.log2(x.abs().max(dim=-1, keepdim=True)[0].clamp(min=1e-8)))
    x_max = 2.0**power
    x_norm = torch.clamp(torch.abs(x) / x_max, 0.0, 1.0)

    lfsr = HardwareLFSR(bit_len + DELAY, hidden_dim, device)
    bits_x = lfsr.generate(x_norm)
    sq_bits = bits_x[DELAY:] & bits_x[:-DELAY]
    v = sq_bits.float().mean(dim=0).mean(dim=-1, keepdim=True) * (x_max**2) + eps

    m_v, e_v = torch.frexp(v)
    is_odd = e_v % 2 != 0
    e_adj = e_v + is_odd.int()
    m_adj = m_v * (0.5 ** is_odd.int())
    m_int8 = torch.clamp(torch.round(m_adj * 255.0) / 255.0, HW_VAR_MIN_FIT, 1.0)

    bp_out = bp_from_stream(m_int8, coeffs["rms"], bit_len, device)
    m_x, e_x = torch.frexp(x)

    sobol = HardwareSobol(bit_len, device)
    pwm = HardwarePWM(bit_len, device)
    bits_mx = sobol.generate(torch.abs(m_x))
    bits_bp = pwm.generate(bp_out)
    m_y = (bits_mx & bits_bp).float().mean(dim=0)

    y = torch.sign(m_x) * (m_y * coeffs["rms_scale"]) * (2.0 ** (e_x - e_adj // 2))
    return y * weight


def fpsc_silu(x, coeffs, bit_len, device):
    x = x.float()
    x_clamped = torch.clamp(x, -8.0, 8.0)
    t_prob = (x_clamped + 8.0) / 16.0
    sigmoid_bp = bp_from_stream(t_prob, coeffs["sigmoid"], bit_len, device)

    m_x, e_x = torch.frexp(x)
    sobol = HardwareSobol(bit_len, device)
    pwm = HardwarePWM(bit_len, device)
    bits_mx = sobol.generate(torch.abs(m_x))
    bits_sig = pwm.generate(sigmoid_bp)
    m_y = (bits_mx & bits_sig).float().mean(dim=0)
    return torch.sign(m_x) * m_y * (2.0**e_x)


def fpsc_softmax(x, coeffs, bit_len, device, dim=-1):
    x = x.float()
    x_norm = x - torch.max(x, dim=dim, keepdim=True)[0]
    y = x_norm / np.log(2.0)
    int_part = torch.floor(y)
    frac_part = y - int_part

    m_exp = bp_from_stream(frac_part, coeffs["exp"], bit_len, device)
    exp_val = m_exp * (2.0 ** (int_part + 1))
    summed = torch.sum(exp_val, dim=dim, keepdim=True)

    m_s, e_s = torch.frexp(summed)
    t_s = torch.clamp((m_s - 0.5) * 2.0, 0.0, 1.0)
    m_inv_s = bp_from_stream(t_s, coeffs["inv"], bit_len, device)

    sobol = HardwareSobol(bit_len, device)
    pwm = HardwarePWM(bit_len, device)
    bits_exp = sobol.generate(m_exp)
    bits_inv = pwm.generate(m_inv_s)
    m_res = (bits_exp & bits_inv).float().mean(dim=0)
    return m_res * (2.0 ** (int_part - e_s + 2))


def parse_layers(layer_arg, num_layers):
    if layer_arg == "all":
        return list(range(num_layers))
    layers = []
    for item in layer_arg.split(","):
        item = item.strip()
        if not item:
            continue
        idx = int(item)
        if idx < 0:
            idx += num_layers
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"Layer index {item} is outside [0, {num_layers - 1}]")
        layers.append(idx)
    return sorted(set(layers))


def format_row(name, stats, threshold):
    mae, rmse, mred, max_mred = stats
    passed = "Yes" if mred < threshold else "No"
    return f"{name:<9} | {mae:>10.6f} | {rmse:>10.6f} | {mred:>8.4f}% | {max_mred:>10.4f}% | {passed:<8}"


def main():
    parser = argparse.ArgumentParser(
        description="Unified component-level FPSC MRED evaluation for RMSNorm, SiLU, and softmax."
    )
    parser.add_argument("--model-path", default="/home/junyang/file/myscripts/llama_3.2")
    parser.add_argument("--layers", default="0,4,8,12,15", help="Comma list or 'all'.")
    parser.add_argument("--bit-length", type=int, default=BIT_LENGTH)
    parser.add_argument("--threshold", type=float, default=5.0, help="Pass threshold in percent.")
    parser.add_argument("--rms-rel-threshold", type=float, default=1e-6)
    parser.add_argument("--silu-rel-threshold", type=float, default=1e-3)
    parser.add_argument("--softmax-rel-threshold", type=float, default=1e-4)
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--max-softmax-captures", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", action="append", default=None, help="Add one prompt. Can be repeated.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 88)
    print("Unified FPSC Component MRED Evaluation")
    print("=" * 88)
    print(f"Model path : {args.model_path}")
    print(f"Device     : {device}")
    print(f"Bit length : {args.bit_length}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model_kwargs = {
        "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
        "device_map": {"": device} if device == "cuda" else None,
        "low_cpu_mem_usage": True,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_kwargs)
    model.eval()

    layers = parse_layers(args.layers, len(model.model.layers))
    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    coeffs = fit_bp_coeffs(device)

    print(f"Layers     : {layers}")
    print(f"Prompts    : {len(prompts)}")
    print(f"Attention  : {args.attn_implementation}")
    print(
        "Rel masks  : "
        f"RMSNorm>|{args.rms_rel_threshold}|, "
        f"SiLU>|{args.silu_rel_threshold}|, "
        f"Softmax>{args.softmax_rel_threshold}"
    )
    print("=" * 88)

    rms_metrics = MetricAccumulator(rel_threshold=args.rms_rel_threshold)
    silu_metrics = MetricAccumulator(rel_threshold=args.silu_rel_threshold)
    softmax_metrics = MetricAccumulator(rel_threshold=args.softmax_rel_threshold)
    softmax_seen = 0

    handles = []

    def make_rms_hook(layer_idx):
        def hook(module, inputs, output):
            x = inputs[0].detach()
            weight = module.weight.detach()
            eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))
            pred = fpsc_rmsnorm(x, weight, eps, coeffs, args.bit_length, device)
            rms_metrics.update(pred, output.detach())

        return hook

    def make_silu_hook(layer_idx):
        def hook(module, inputs, output):
            x = output.detach()
            pred = fpsc_silu(x, coeffs, args.bit_length, device)
            target = F.silu(x.float())
            silu_metrics.update(pred, target)

        return hook

    for layer_idx in layers:
        layer = model.model.layers[layer_idx]
        handles.append(layer.input_layernorm.register_forward_hook(make_rms_hook(layer_idx)))
        handles.append(layer.mlp.gate_proj.register_forward_hook(make_silu_hook(layer_idx)))

    original_softmax = F.softmax

    def capturing_softmax(input_tensor, dim=None, _stacklevel=3, dtype=None):
        nonlocal softmax_seen
        target = original_softmax(input_tensor, dim=dim, dtype=dtype)

        is_attention_softmax = input_tensor.dim() == 4 and dim == -1
        if is_attention_softmax and softmax_seen < args.max_softmax_captures:
            pred = fpsc_softmax(input_tensor.detach(), coeffs, args.bit_length, device, dim=dim)
            softmax_metrics.update(pred, target.detach().float())
            softmax_seen += 1

        return target

    F.softmax = capturing_softmax

    try:
        with torch.no_grad():
            for idx, prompt in enumerate(prompts, start=1):
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                model(**inputs)
                print(f"Processed prompt {idx}/{len(prompts)}")
    finally:
        F.softmax = original_softmax
        for handle in handles:
            handle.remove()

    print("\n" + "-" * 88)
    print(f"{'Component':<9} | {'MAE':>10} | {'RMSE':>10} | {'MRED':>9} | {'Max MRED':>11} | {'Pass <5%':<8}")
    print("-" * 88)
    print(format_row("RMSNorm", rms_metrics.summary(), args.threshold))
    print(format_row("SiLU", silu_metrics.summary(), args.threshold))
    print(format_row("Softmax", softmax_metrics.summary(), args.threshold))
    print("-" * 88)
    print(f"Softmax captures: {softmax_seen}")

    if softmax_seen == 0:
        print("Warning: no attention softmax call was captured. Check the transformers attention backend.")


if __name__ == "__main__":
    main()
