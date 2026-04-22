import torch
import torch.nn.functional as F


def entropy_from_logits(logits):
    probs = F.softmax(logits, dim=-1)
    return -(probs * torch.log(probs + 1e-9)).sum(dim=-1)


def get_all_lif_layers(model):
    """
    Collect ALL LIF layers dynamically since architecture changed.
    """
    from models.snn_layers import LIFLayer
    layers = []
    for m in model.modules():
        if isinstance(m, LIFLayer):
            layers.append(m)
    return layers


def simulate_slice(model, pts_slice):
    """
    Forward a slice WITHOUT affecting real membrane states.
    """
    lif_layers = get_all_lif_layers(model)
    is_snn = len(lif_layers) > 0

    # Save membrane states
    # If a layer's mem is None (e.g., backbone before its first forward_step call),
    # it means it hasn't been initialized yet. We can just save None.
    saved_states = [layer.mem.clone() if layer.mem is not None else None for layer in lif_layers]
    saved_spikes = [layer.spike_count.clone() if getattr(layer, 'spike_count', None) is not None else None for layer in lif_layers]
    saved_accum_logits = model.accum_logits.clone() if getattr(model, 'accum_logits', None) is not None else None

    # Simulate forward
    if is_snn:
        logits = model.forward_step(pts_slice, collect_spikes=False)
    else:
        logits = model.forward_step(pts_slice)

    # Restore states
    for layer, mem, spk in zip(lif_layers, saved_states, saved_spikes):
        if mem is None:
            layer.mem = None
            layer.spike_count = None
        else:
            layer.mem = mem.clone()
            if spk is not None:
                layer.spike_count = spk.clone()
            else:
                layer.spike_count = None

    if getattr(model, 'accum_logits', None) is not None and saved_accum_logits is not None:
        model.accum_logits = saved_accum_logits.clone()

    return logits


def entropy_order_slices(model, pts, slice_idx_list, device, threshold=0.5):
    """
    Order slices using entropy and check early exit.
    """
    remaining = list(range(len(slice_idx_list)))
    ordered = []

    lif_layers = get_all_lif_layers(model)
    is_snn = len(lif_layers) > 0

    if is_snn:
        model.reset_state(batch_size=1, device=device, collect_spikes=True)

    logits_real = None

    for t in range(len(slice_idx_list)):

        entropies = []

        # Evaluate each remaining slice
        for i in remaining:
            idx = slice_idx_list[i]
            pts_slice = pts[:, idx, :]
            logits_sim = simulate_slice(model, pts_slice)
            H = entropy_from_logits(logits_sim)
            entropies.append((H.item(), i))

        # Pick lowest-entropy slice
        _, best_i = min(entropies, key=lambda x: x[0])

        # Feed it for REAL
        idx = slice_idx_list[best_i]
        pts_slice = pts[:, idx, :]
        
        if is_snn:
            logits_real = model.forward_step(pts_slice, collect_spikes=True)
        else:
            logits_real = model.forward_step(pts_slice)

        ordered.append(best_i)
        remaining.remove(best_i)

        # Early exit check (margin-based)
        probs = F.softmax(logits_real, dim=-1)
        top2 = probs.topk(2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).item()
        
        # Calculate total spike count till now
        total_spikes = sum([torch.sum(layer.spike_count).item() for layer in lif_layers if layer.spike_count is not None]) if is_snn else 0

        if margin > threshold:
            pred = logits_real.argmax(dim=-1).item()
            return pred, t + 1, ordered, total_spikes

    # No early exit → final prediction
    pred = logits_real.argmax(dim=-1).item()
    total_spikes = sum([torch.sum(layer.spike_count).item() for layer in lif_layers if layer.spike_count is not None]) if is_snn else 0
    return pred, len(slice_idx_list), ordered, total_spikes
