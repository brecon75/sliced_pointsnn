import os
import torch
import numpy as np
import math
import time
from torch.utils.data import Dataset

# -------------------------------
# Augmentation function
# -------------------------------
def augment_pointcloud(pts):
    theta = torch.rand(1).item() * 2 * math.pi - math.pi
    rot = torch.tensor([
        [math.cos(theta), 0, math.sin(theta)],
        [0, 1, 0],
        [-math.sin(theta), 0, math.cos(theta)]
    ], device=pts.device, dtype=pts.dtype)
    pts = pts @ rot.T

    jitter = torch.randn_like(pts) * 0.01
    jitter = torch.clamp(jitter, -0.02, 0.02)
    pts = pts + jitter

    scale = torch.rand(1).item() * (1.25 - 0.8) + 0.8
    pts = pts * scale

    trans = (torch.rand(1, 3, device=pts.device, dtype=pts.dtype) * 0.2) - 0.1
    pts = pts + trans

    N = pts.shape[0]
    drop_ratio = torch.rand(1).item() * (0.20 - 0.05) + 0.05
    num_keep = int(N * (1.0 - drop_ratio))

    keep_idx = torch.randperm(N)[:num_keep]
    pts_kept = pts[keep_idx]

    if num_keep < N:
        pad_idx = torch.randint(0, num_keep, (N - num_keep,), device=pts.device)
        pts = torch.cat([pts_kept, pts_kept[pad_idx]], dim=0)
    else:
        pts = pts_kept

    pts = pts[torch.randperm(N)]
    return pts


# -------------------------------
# Dataset class
# -------------------------------
class ModelNetDataset(Dataset):

    def __init__(self, root='./ModelNet40_npy', num_points=1024, split='train', seed=None):

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.root = root
        self.num_points = num_points
        self.split = split

        print(f"\n[DATASET] Loading Dataset from {self.root}")

        self.classes = sorted([
            d for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d))
        ])

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        print(f"[DATASET] Found {len(self.classes)} classes")

        self.files = self._scan_files()

        print(f"[DATASET] Found {len(self.files)} files")

        print("[DATASET] Loading all samples into memory...")

        self.data, self.labels = self._load_all()

        print(f"[DATASET] Done. Total samples: {len(self.labels)}\n")


    def _scan_files(self):
        items = []

        for class_name in self.classes:

            class_path = os.path.join(self.root, class_name, self.split)

            if not os.path.isdir(class_path):
                continue

            label = self.class_to_idx[class_name]

            for f in os.listdir(class_path):

                if f.endswith('.npy') or f.endswith('.txt'):
                    items.append((os.path.join(class_path, f), label))

        return items


    def _load_points(self, path):

        if path.endswith('.npy'):
            pts = np.load(path).astype(np.float32)
        else:
            pts = np.loadtxt(path).astype(np.float32)

        return pts


    def _load_all(self):

        cache_path = os.path.join(
            self.root,
            f"cache_{self.split}_{self.num_points}_2.pt"
        )

        if os.path.exists(cache_path):
            print(f"[CACHE] Loading cached dataset from {cache_path}")
            cached = torch.load(cache_path, weights_only=False)
            return cached['data'], cached['labels']

        print("\n[CACHE] No cache found")
        print("[CACHE] Building dataset cache...\n")

        start_time = time.time()

        all_pts = []
        all_labels = []

        total_files = len(self.files)

        for i, (path, label) in enumerate(self.files):

            if i % 200 == 0 or i == total_files - 1:
                elapsed = time.time() - start_time
                pct = (i + 1) / total_files * 100

                print(
                    f"[LOAD] {i+1}/{total_files} "
                    f"({pct:.2f}%) "
                    f"| {elapsed:.1f}s elapsed"
                )

            pts = self._load_points(path)

            if pts.shape[0] >= self.num_points:
                idx = np.random.choice(
                    pts.shape[0],
                    self.num_points,
                    replace=False
                )
                pts = pts[idx]

            else:
                pad = self.num_points - pts.shape[0]

                pts = np.vstack([
                    pts,
                    pts[np.random.choice(
                        pts.shape[0],
                        pad,
                        replace=True
                    )]
                ])

            all_pts.append(pts)
            all_labels.append(label)

        data = np.array(all_pts)
        labels = np.array(all_labels)

        elapsed_total = time.time() - start_time

        print(f"\n[CACHE] Dataset preprocessing finished in {elapsed_total:.2f}s")

        print(f"[CACHE] Saving cache to {cache_path}")

        torch.save(
            {'data': data, 'labels': labels},
            cache_path
        )

        print("[CACHE] Cache saved\n")

        return data, labels


    def __len__(self):
        return len(self.labels)


    def __getitem__(self, idx):

        pts = torch.tensor(self.data[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        center = pts.mean(dim=0, keepdim=True)
        pts = pts - center

        scale = torch.max(torch.norm(pts, dim=1))
        pts = pts / scale

        if self.split == 'train':
            pts = augment_pointcloud(pts)

        return pts, label