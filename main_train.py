import collections
import torch
import argparse
import os
import json
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from data.modelnet import ModelNetDataset
from training.optimizers import build_optimizer
from training.train_loop import train_one_epoch
from training.train_full import train_full_epoch

from models.dgcnn_models_mini import (
    DGCNN_ANN,
    DGCNN_SNN_Small,
    DGCNN_SNN_Medium,
    DGCNN_SNN_Large
)

def plot_metrics(history, out_dir):
    epochs = [h['epoch'] for h in history]
    
    plt.figure()
    plt.plot(epochs, [h['train_loss'] for h in history], label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(out_dir, 'loss_curve.png'))
    plt.close()
    
    plt.figure()
    plt.plot(epochs, [h['train_accuracy'] for h in history], label='Train Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(os.path.join(out_dir, 'accuracy_curve.png'))
    plt.close()
    
    if 'lr' in history[0]:
        plt.figure()
        plt.plot(epochs, [h['lr'] for h in history], label='Learning Rate')
        plt.xlabel('Epoch')
        plt.ylabel('LR')
        plt.legend()
        plt.savefig(os.path.join(out_dir, 'lr_curve.png'))
        plt.close()
        
    if 'early_accuracy' in history[0] and history[0]['early_accuracy'] is not None:
        plt.figure()
        slice_accs = [h['early_accuracy'] for h in history]
        num_slices = len(slice_accs[0])
        for s in range(num_slices):
            plt.plot(epochs, [sa[s] for sa in slice_accs], label=f'Slice {s+1}')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.savefig(os.path.join(out_dir, 'slice_accuracy.png'))
        plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["ann", "snn_small", "snn_medium", "snn_large"])
    parser.add_argument("--epochs", type=int, default=100) # Ignored for loop, used for T_max
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_root", type=str, default="/content/drive/MyDrive/ModelNet40")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_map = {
        "ann": DGCNN_ANN,
        "snn_small": DGCNN_SNN_Small,
        "snn_medium": DGCNN_SNN_Medium,
        "snn_large": DGCNN_SNN_Large
    }
    
    model = model_map[args.model](num_classes=40).to(device)
    
    ds = ModelNetDataset(
        root=args.data_root,
        split="train",
        num_points=1024
    )

    kwargs = {'num_workers': 2, 'pin_memory': True} if device == 'cuda' else {}
    dataloader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, **kwargs)

    is_snn = "snn" in args.model
    weight_decay = 5e-5 if is_snn else 1e-4

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=weight_decay)
    
    warmup_epochs = 10
    T_max = args.epochs
    
    scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
    scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max - warmup_epochs, eta_min=1e-5)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])

    history = []
    
    ckpt_dir = f"/content/drive/MyDrive/purdueproj/checkpoints/{args.model.upper()}"
    plot_dir = f"/content/drive/MyDrive/purdueproj/plots/{args.model.upper()}"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs("/content/drive/MyDrive/purdueproj/logs", exist_ok=True)
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 20
    last_5_checkpoints = collections.deque(maxlen=5)
    
    epoch = 0
    while True:
        print(f"\n===== Epoch {epoch} CI={args.model.upper()} =====")
        current_lr = optimizer.param_groups[0]['lr']
        
        label_smoothing = 0.05 if is_snn else 0.1
        if "ann" in args.model:
            loss, acc = train_full_epoch(model, dataloader, optimizer, device, verbose_every=5, label_smoothing=label_smoothing)
            aux_loss = None
            slice_accs = None
        else:
            loss, aux_loss, acc, slice_accs = train_one_epoch(
                model, dataloader, optimizer, device, num_slices=8, aux_weight=0.3, verbose_every=5, label_smoothing=label_smoothing
            )
            
        scheduler.step()
        
        stat = {
            "epoch": epoch,
            "train_loss": loss,
            "train_accuracy": acc,
            "aux_loss": aux_loss,
            "early_accuracy": slice_accs,
            "lr": current_lr
        }
        history.append(stat)
        
        with open(f"/content/drive/MyDrive/purdueproj/logs/{args.model}.json", "w") as f:
            json.dump(history, f, indent=4)
            
        plot_metrics(history, plot_dir)
        
        ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch}.pth")
        torch.save(model.state_dict(), ckpt_path)
        last_5_checkpoints.append(ckpt_path)
        
        for f in os.listdir(ckpt_dir):
            if f.startswith("epoch_") and f.endswith(".pth"):
                full_path = os.path.join(ckpt_dir, f)
                if full_path not in last_5_checkpoints:
                    os.remove(full_path)
        
        if loss < best_loss - 1e-4:
            best_loss = loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pth"))
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Converged! Loss hasn't improved for {patience} epochs.")
            break
            
        epoch += 1

if __name__ == "__main__":
    main()
