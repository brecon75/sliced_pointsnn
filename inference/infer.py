import torch
from tqdm import tqdm
from inference.ordering_entropy import entropy_order_slices, get_all_lif_layers
from data.slicing import slice_radial_batch
try:
    from fvcore.nn import FlopCountAnalysis, parameter_count
    HAS_FVCORE = True
except ImportError:
    HAS_FVCORE = False

def inference_full(model, dataloader, device):
    """
    Evaluates Full model.
    Computes Params, and avg_spikes.
    """
    model.eval()
    correct = 0
    total = 0
    total_spikes = 0
    is_snn = 'SNN' in model.__class__.__name__

    with torch.no_grad():
        for pts, target in tqdm(dataloader, desc="Inference Full", leave=False):
            pts = pts.to(device)
            target = target.to(device)

            if is_snn:
                 logits = model.forward_full(pts, collect_spikes=True)
                 batch_spikes = sum([torch.sum(layer.spike_count).item() for layer in get_all_lif_layers(model) if layer.spike_count is not None])
                 total_spikes += batch_spikes
            else:
                 logits = model.forward_full(pts)
                 
            pred = logits.argmax(dim=-1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    acc = correct / total
    avg_spikes = total_spikes / total if is_snn else 0.0
    return acc, avg_spikes

def inference_slice(model, dataloader, num_slices, device, threshold=0.5):
    """
    Evaluates models incrementally. 
    For SNN: early exit using entropy ordering.
    For ANN: progressive accumulation of slices.
    """
    model.eval()
    is_snn = 'SNN' in model.__class__.__name__

    if is_snn:
        correct = 0
        total = 0
        total_spikes_accum = 0
        exit_steps = []
        with torch.no_grad():
            for pts, target in tqdm(dataloader, desc="Inference Slice (SNN)", leave=False):
                B, N, _ = pts.shape
                pts = pts.to(device)
                target = target.to(device)
                
                batch_indices = slice_radial_batch(pts, T=num_slices)
                pts_per_slice = N // num_slices

                for b in range(B):
                    single_pts = pts[b:b+1]
                    single_target = target[b].item()

                    slice_idx_list = []
                    for i in range(num_slices):
                        start = i * pts_per_slice
                        end = (i + 1) * pts_per_slice
                        slice_idx_list.append(batch_indices[b, start:end])

                    pred, exit_step, _, total_spikes = entropy_order_slices(
                        model, single_pts, slice_idx_list, device, threshold=threshold
                    )
                    
                    if pred == single_target:
                        correct += 1
                    total += 1
                    total_spikes_accum += total_spikes
                    exit_steps.append(exit_step)

        acc = correct / total
        avg_spikes = total_spikes_accum / total
        avg_exit_step = sum(exit_steps) / len(exit_steps)
        return acc, avg_exit_step, avg_spikes, exit_steps, None
    else:
        correct_per_slice = [0] * num_slices
        total = 0
        with torch.no_grad():
            for pts, target in tqdm(dataloader, desc="Inference Slice (ANN)", leave=False):
                B, N, _ = pts.shape
                pts = pts.to(device)
                target = target.to(device)
                batch_indices = slice_radial_batch(pts, T=num_slices)
                gather_indices = batch_indices.unsqueeze(-1).expand(-1, -1, 3)
                pts_sorted = torch.gather(pts, 1, gather_indices)
                
                pts_per_slice = N // num_slices
                for i in range(1, num_slices + 1):
                    pts_accum = pts_sorted[:, :i * pts_per_slice, :]
                    logits = model.forward_full(pts_accum)
                    pred = logits.argmax(dim=-1)
                    correct_per_slice[i-1] += (pred == target).sum().item()
                total += B
        acc_vs_time = [c / total for c in correct_per_slice]
        return acc_vs_time[-1], num_slices, 0.0, [num_slices] * total, acc_vs_time
