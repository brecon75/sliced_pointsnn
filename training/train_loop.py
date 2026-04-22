import torch
import time
from training.loss_functions import ce_loss_final, ce_loss_aux
from training.metrics import accuracy
from data.slicing import slice_radial_batch

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    num_slices=8,
    aux_weight=0.3,
    verbose_every=20,
    label_smoothing=0.0
):
    model.train()

    total_final_loss = 0.0
    total_aux_loss = 0.0
    total_acc = 0.0
    
    total_slice_accs = [0.0] * num_slices
    count = 0

    start_time = time.time()
    total_batches = len(dataloader)

    print(f"\n[TRAIN-SLICE] Total batches: {total_batches}")

    for batch_idx, (pts, labels) in enumerate(dataloader):
        pts = pts.to(device)
        labels = labels.to(device)
        B = pts.size(0)

        if hasattr(model, "reset_state"):
            model.reset_state(batch_size=B, device=device)

        batch_indices = slice_radial_batch(pts, T=num_slices)
        gather_indices = batch_indices.unsqueeze(-1).expand(-1, -1, 3)
        pts_sorted = torch.gather(pts, 1, gather_indices)
        
        B, N, C = pts_sorted.shape
        points_per_slice = N // num_slices
        pts_slices = pts_sorted.view(B, num_slices, points_per_slice, C)

        logits_all = []
        
        for t in range(num_slices):
            pts_slice_batch = pts_slices[:, t, :, :]
            logits_t = model.forward_step(pts_slice_batch)
            logits_all.append(logits_t)

        loss_final = ce_loss_final(logits_all[-1], labels, label_smoothing=label_smoothing)
        loss_aux = ce_loss_aux(logits_all, labels, aux_weight, label_smoothing=label_smoothing)
        loss = loss_final + loss_aux

        optimizer.zero_grad()
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Metrics
        acc_final = accuracy(logits_all[-1], labels)
        
        for t in range(num_slices):
            total_slice_accs[t] += accuracy(logits_all[t], labels)
            
        total_final_loss += loss_final.item()
        total_aux_loss += loss_aux.item()
        total_acc += acc_final
        count += 1

        if (batch_idx + 1) % verbose_every == 0:
            elapsed = time.time() - start_time
            avg_loss = total_final_loss / count
            avg_acc = total_acc / count
            lr = optimizer.param_groups[0]["lr"]

            print(
                f"[{batch_idx+1}/{total_batches}] "
                f"Loss: {loss_final.item():.4f} | "
                f"Aux: {loss_aux.item():.4f} | "
                f"AccEnd: {avg_acc:.3f} | "
                f"LR: {lr:.6f} | "
                f"Time: {elapsed:.1f}s"
            )

    print("[TRAIN-SLICE] Epoch complete.")

    return (
        total_final_loss / count,
        total_aux_loss / count,
        total_acc / count,
        [acc / count for acc in total_slice_accs]
    )
