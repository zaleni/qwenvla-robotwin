import torch
import numpy as np
import webdataset as wds
from tqdm import tqdm
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.normalizer.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

# ================= 配置 =================
DATASET_PATH = "/home/jiangjiahao/data/rdt2_robotwin/rdt2_robotwin_shards/shard-{000000..000247}.tar"

# 建议换个新文件名，避免覆盖旧的 action-only normalizer
OUTPUT_PT_PATH = "/home/jiangjiahao/data/rdt2_robotwin/robotwin_joint_14d_action_state_normalizer.pt"

ACTION_DIM = 14
STATE_DIM = 14
MAX_SAMPLES = None
EPS = 1e-6
# =======================================

def build_minmax_normalizer(x: torch.Tensor, eps: float = 1e-6) -> SingleFieldLinearNormalizer:
    """
    x: (N, D) float tensor
    map to [-1, 1] by per-dim min-max
    """
    x_min = x.min(dim=0).values
    x_max = x.max(dim=0).values
    x_mean = x.mean(dim=0)
    x_std = x.std(dim=0)

    range_val = x_max - x_min
    range_val[range_val < eps] = 1.0

    scale = 2.0 / range_val
    offset = -1.0 - x_min * scale

    input_stats = {"min": x_min, "max": x_max, "mean": x_mean, "std": x_std}
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale,
        offset=offset,
        input_stats_dict=input_stats,
    )

def main():
    # 同时读取 action/state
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

    all_actions = np.asarray(all_actions, dtype=np.float32)  # (N, T, 14)
    all_states = np.asarray(all_states, dtype=np.float32)    # (N, 14)

    action_x = torch.from_numpy(all_actions).float().view(-1, ACTION_DIM)  # (N*T, 14)
    state_x  = torch.from_numpy(all_states).float().view(-1, STATE_DIM)    # (N, 14)

    print(f"Calculating action stats on: {action_x.shape}")
    print(f"Calculating state  stats on: {state_x.shape}")

    normalizer = LinearNormalizer()
    normalizer["action"] = build_minmax_normalizer(action_x, eps=EPS)
    normalizer["state"]  = build_minmax_normalizer(state_x,  eps=EPS)

    normalizer.save(OUTPUT_PT_PATH)
    print(f"Saved normalizer to {OUTPUT_PT_PATH}")

if __name__ == "__main__":
    main()