import webdataset as wds
import numpy as np

DATASET = "/home/jiangjiahao/data/rdt2_robotwin/rdt2_robotwin_shards/shard-{000000..000247}.tar"
MAX = 20000

ds = wds.WebDataset(DATASET).decode().to_tuple("state.npy")
xs = []
for i, (s,) in enumerate(ds):
    if i >= MAX: break
    s = np.asarray(s, dtype=np.float32).reshape(-1)  # (14,)
    xs.append(s)

x = np.stack(xs, axis=0)  # (N,14)
print("shape:", x.shape)
print("min:", x.min(axis=0))
print("max:", x.max(axis=0))
print("mean:", x.mean(axis=0))
print("std:", x.std(axis=0))