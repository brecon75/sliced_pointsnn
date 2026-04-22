import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import your dataset
from data.modelnet import ModelNetDataset, augment_pointcloud  

# ----------------------------
# Utility function for plotting
# ----------------------------
def plot_pointcloud(ax, pts, title):
    ax.scatter(
        pts[:, 0].cpu().numpy(),
        pts[:, 1].cpu().numpy(),
        pts[:, 2].cpu().numpy(),
        s=3,
        color='black'
    )
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1,1,1])  # equal aspect


# ----------------------------
# Visualisation script
# ----------------------------
def visualize_sample(idx=0, root="/content/drive/MyDrive/ModelNet40", num_points=1024):

    # Load a single sample WITHOUT augmentation
    ds = ModelNetDataset(root=root, num_points=num_points, split='train')
    raw_pts = torch.tensor(ds.data[idx], dtype=torch.float32)

    # ---- Apply base normalization exactly like in __getitem__ ----
    pts = raw_pts.clone()
    center = pts.mean(dim=0, keepdim=True)
    pts = pts - center
    scale = torch.max(torch.norm(pts, dim=1))
    pts = pts / scale

    normalized_pts = pts.clone()

    # ---- Apply augmentation ----
    augmented_pts = augment_pointcloud(pts.clone())

    # ----------------------------
    # Plot before & after
    # ----------------------------
    fig = plt.figure(figsize=(12, 6))

    ax1 = fig.add_subplot(121, projection='3d')
    plot_pointcloud(ax1, normalized_pts, "Normalized Point Cloud\n(Before Augmentation)")

    ax2 = fig.add_subplot(122, projection='3d')
    plot_pointcloud(ax2, augmented_pts, "After Augmentation\n(Rotation + Jitter + Scaling + Dropout)")

    plt.tight_layout()
    plt.savefig("/content/drive/MyDrive/purdueproj/pic.png")


if __name__ == "__main__":
    visualize_sample(idx=0)