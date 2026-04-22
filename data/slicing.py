import torch

def slice_random(points, T=8):
    N = points.shape[0]
    perm = torch.randperm(N)
    return torch.chunk(perm, T)


def slice_radial(points, T=8):
    center = points.mean(dim=0)
    dist = torch.norm(points - center, dim=1)
    perm = torch.argsort(dist)   # inner → outer
    return torch.chunk(perm, T)

def slice_radial_batch(points, T=8):
    """
    Vectorized radial slicing for a batch of point clouds.
    points: [B, N, 3]
    return: indices [B, N] sorted by distance from center
    """
    B, N, _ = points.shape
    center = points.mean(dim=1, keepdim=True)  # [B, 1, 3]
    dist = torch.norm(points - center, dim=2)  # [B, N]
    perm = torch.argsort(dist, dim=1)          # [B, N]
    
    return perm # Returns sorted indices for the whole cloud

def slice_pca(points, T=8):
    X = points - points.mean(dim=0)
    U, S, V = torch.pca_lowrank(X)
    pc1 = V[:, 0]
    proj = X @ pc1
    perm = torch.argsort(proj)
    return torch.chunk(perm, T)
