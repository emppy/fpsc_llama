#Clamp 范围: [-8.0, 8.0]
#----------------------------------------------------------------------
#Layer    | Outlier (%)     | Mean AE (MAE)      | Max AE (MaxAE)    
#----------------------------------------------------------------------
#Layer 0  | 0.000000        | 0.00000000         | 0.0000            
#Layer 1  | 0.002325        | 0.00024457         | 10.5183           
#Layer 2  | 0.000000        | 0.00000000         | 0.0000            
#Layer 3  | 0.000000        | 0.00000000         | 0.0000            
#Layer 4  | 0.000000        | 0.00000000         | 0.0000            
#Layer 5  | 0.000000        | 0.00000000         | 0.0000            
#Layer 6  | 0.000000        | 0.00000000         | 0.0000            
#Layer 7  | 0.000000        | 0.00000000         | 0.0000            
#Layer 8  | 0.000000        | 0.00000000         | 0.0000            
#Layer 9  | 0.000000        | 0.00000000         | 0.0000            
#Layer 10 | 0.000000        | 0.00000000         | 0.0000            
#Layer 11 | 0.000000        | 0.00000000         | 0.0000            
#Layer 12 | 0.000000        | 0.00000000         | 0.0000            
#Layer 13 | 0.000000        | 0.00000000         | 0.0000            
#Layer 14 | 0.006975        | 0.00004500         | 1.9319            
#Layer 15 | 0.006975        | 0.00000629         | 0.2662            
#----------------------------------------------------------------------
#全模型平均 MAE 估算: 0.00001849

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/home/junyang/file/myscripts/llama_3.2"

print("正在加载模型...")
model = AutoModelForCausalLM.from_pretrained(
    model_path, 
    dtype=torch.float16, 
    device_map={"": "cuda:0"}, 
    low_cpu_mem_usage=True
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 设置你的 SC 映射边界
c_min, c_max = -8.0, 8.0

layer_errors = []

def get_hook(layer_idx):
    def hook_fn(module, input, output):
        x = input[0].detach().float()
        
        # 1. 准确的 SiLU 结果
        silu_acc = F.silu(x)
        
        # 2. Clamp 后的 SiLU 结果
        x_clamped = torch.clamp(x, c_min, c_max)
        silu_clamped = F.silu(x_clamped)
        
        # 3. 计算误差
        diff = torch.abs(silu_acc - silu_clamped)
        
        # 统计超出边界的比例 (Outlier Ratio)
        outlier_ratio = ((x < c_min) | (x > c_max)).float().mean().item()
        
        layer_errors.append({
            'layer': layer_idx,
            'mae': diff.mean().item(),
            'max_ae': diff.max().item(),
            'outlier_ratio': outlier_ratio * 100  # 转为百分比
        })
    return hook_fn

# 注册 Hook
handles = []
for i, layer in enumerate(model.model.layers):
    h = layer.mlp.gate_proj.register_forward_hook(get_hook(i))
    handles.append(h)

# 运行推理
prompt = "The integration of stochastic computing in large language models requires careful analysis of activation distributions across all transformer layers."
inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

print("正在计算每层的激活误差...")
with torch.no_grad():
    model(**inputs)

for h in handles:
    h.remove()

# 打印结果表
print("\n" + "="*70)
print(f"Clamp 范围: [{c_min}, {c_max}]")
print("-" * 70)
print(f"{'Layer':<8} | {'Outlier (%)':<15} | {'Mean AE (MAE)':<18} | {'Max AE (MaxAE)':<18}")
print("-" * 70)

global_mae_sum = 0
for stat in layer_errors:
    print(f"Layer {stat['layer']:<2} | {stat['outlier_ratio']:<15.6f} | {stat['mae']:<18.8f} | {stat['max_ae']:<18.4f}")
    global_mae_sum += stat['mae']

print("-" * 70)
print(f"全模型平均 MAE 估算: {global_mae_sum / len(layer_errors):.8f}")
print("="*70)