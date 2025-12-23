import torch
import numpy as np
import webdataset as wds
from tqdm import tqdm
import sys
import os
import torch.nn as nn

# 假设脚本在 rdt2 项目根目录或 scripts 目录下，需要引用项目路径
# 如果报错找不到模块，请调整这里的 append 路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.normalizer.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

# ================= 配置 =================
DATASET_PATH = "/home/jiangjiahao/data/rdt2_robotwin/rdt2_robotwin_shards/shard-{000000..000247}.tar"

# 输出文件路径
OUTPUT_PT_PATH = "/home/jiangjiahao/data/rdt2_robotwin/robotwin_joint_14d_action_state_normalizer_percentile.pt"

ACTION_DIM = 14
STATE_DIM = 14
MAX_SAMPLES = None
EPS = 1e-6

# --- 新增：分位数设置 ---
# 使用 1% 和 99% 分位数代替绝对 Min/Max，剔除离群值影响
# 如果想要绝对 Min/Max，设为 0.0 和 1.0 即可
MIN_PERCENTILE = 0.01 
MAX_PERCENTILE = 0.99
# =======================================

def build_minmax_normalizer(x: torch.Tensor, eps: float = 1e-6, min_p: float = 0.0, max_p: float = 1.0) -> SingleFieldLinearNormalizer:
    """
    x: (N, D) float tensor
    map to [-1, 1] by per-dim min-max (or percentile-based range)
    """
    # 确保数据是浮点型
    if x.dtype != torch.float32 and x.dtype != torch.float64:
        x = x.float()

    # 计算统计量
    # 注意：mean 和 std 仍然使用全体数据计算，仅作统计参考
    x_mean = x.mean(dim=0)
    x_std = x.std(dim=0)

    # 计算边界 (Min/Max 或 Percentile)
    if min_p <= 0.0 and max_p >= 1.0:
        # 使用绝对 Min/Max
        print("Using absolute Min/Max for normalization bounds.")
        x_min = x.min(dim=0).values
        x_max = x.max(dim=0).values
    else:
        # 使用分位数
        # torch.quantile 需要 PyTorch 1.7+
        print(f"Using Percentile bounds: {min_p*100}% - {max_p*100}%")
        # quantile 的 q 参数需要是 tensor 或 float，这里传入 float 即可
        x_min = torch.quantile(x, q=min_p, dim=0)
        x_max = torch.quantile(x, q=max_p, dim=0)

    # 计算缩放参数
    # 目标：将 [x_min, x_max] 映射到 [-1, 1]
    # 公式：x' = (x - x_min) / (x_max - x_min) * 2 - 1
    #      x' = x * (2 / range) + (-1 - x_min * (2 / range))
    range_val = x_max - x_min
    range_val[range_val < eps] = 1.0 # 避免除零

    scale = 2.0 / range_val
    offset = -1.0 - x_min * scale

    # input_stats 记录的是用于计算 scale 的“有效边界”
    # 这样 unnormalize(-1) 就会得到 x_min (即分位数下界)
    input_stats = {
        "min": x_min, 
        "max": x_max, 
        "mean": x_mean, 
        "std": x_std
    }
    
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale,
        offset=offset,
        input_stats_dict=input_stats,
    )

def main():
    # 检查路径
    if not os.path.dirname(OUTPUT_PT_PATH):
        # 如果是当前目录文件名，os.path.dirname 为空串
        pass
    else:
        os.makedirs(os.path.dirname(OUTPUT_PT_PATH), exist_ok=True)

    # 同时读取 action/state
    # 确保 decode() 能够正确处理 npy
    dataset = wds.WebDataset(DATASET_PATH).decode().to_tuple("action.npy", "state.npy")

    all_actions = []
    all_states = []
    print("Collecting samples for normalization...")

    for i, (action, state) in tqdm(enumerate(dataset)):
        if MAX_SAMPLES is not None and i >= MAX_SAMPLES:
            break

        action = np.asarray(action, dtype=np.float32)  # (T, 14)
        state = np.asarray(state, dtype=np.float32)    # (14,) or (1,14)

        if action.shape[-1] != ACTION_DIM:
            print(f"Warning: Skipping sample {i} with unexpected action shape {action.shape}")
            continue

        state = state.reshape(-1)  # -> (14,)
        if state.shape[0] != STATE_DIM:
            print(f"Warning: Skipping sample {i} with unexpected state shape {state.shape}")
            continue

        all_actions.append(action)
        all_states.append(state)

    if len(all_actions) == 0:
        print("No data found!")
        return

    # 转换为 numpy 数组
    all_actions = np.asarray(all_actions, dtype=np.float32)  # (N, T, 14)
    all_states = np.asarray(all_states, dtype=np.float32)    # (N, 14)

    # 转换为 Torch Tensor
    # view(-1, DIM) 会把时间步 T 也展平，合并进 N
    action_x = torch.from_numpy(all_actions).float().view(-1, ACTION_DIM)
    state_x  = torch.from_numpy(all_states).float().view(-1, STATE_DIM)

    print(f"Calculating action stats on: {action_x.shape}")
    print(f"Calculating state  stats on: {state_x.shape}")

    normalizer = LinearNormalizer()
    
    # 构建 Normalizer，传入分位数参数
    print("Building Action Normalizer...")
    normalizer["action"] = build_minmax_normalizer(
        action_x, 
        eps=EPS, 
        min_p=MIN_PERCENTILE, 
        max_p=MAX_PERCENTILE
    )
    
    print("Building State Normalizer...")
    normalizer["state"]  = build_minmax_normalizer(
        state_x,  
        eps=EPS, 
        min_p=MIN_PERCENTILE, 
        max_p=MAX_PERCENTILE
    )

    normalizer.save(OUTPUT_PT_PATH)
    print(f"Saved normalizer to {OUTPUT_PT_PATH}")

    # 简单的验证打印
    print("\n=== Validation ===")
    print("Action Scale:", normalizer["action"].params_dict['scale'][:4])
    print("Action Offset:", normalizer["action"].params_dict['offset'][:4])
    
    # 测试一下 stats 里的 min 值是否等于分位数
    act_min = normalizer["action"].get_input_stats()['min']
    print("Action Stats Min (approx 1%):", act_min[:4])

if __name__ == "__main__":
    main()