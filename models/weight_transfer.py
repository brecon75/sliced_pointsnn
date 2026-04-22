import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

def fold_batchnorm(linear_layer, bn_layer):
    """
    Folds a BatchNorm1d layer into a preceding Linear layer.
    Returns the new folded weights and biases.
    """
    w = linear_layer.weight.data
    b = linear_layer.bias.data if linear_layer.bias is not None else torch.zeros(w.size(0), device=w.device)

    gamma = bn_layer.weight.data
    beta = bn_layer.bias.data
    mean = bn_layer.running_mean
    var = bn_layer.running_var
    eps = bn_layer.eps

    std = torch.sqrt(var + eps)
    
    # W' = W * (gamma / std)
    # factor needs to be applied to each output channel
    factor = gamma / std
    factor_view = factor.view(-1, *([1] * (w.dim() - 1)))
    w_folded = w * factor_view
    
    # b' = (b - mean) * (gamma / std) + beta
    b_folded = (b - mean) * factor + beta

    return w_folded, b_folded

def apply_weight_scaling(w, b, target=1.0):
    """
    Normalizes weights and biases by max-norm for membrane stability.
    """
    max_weight = torch.max(torch.abs(w)).item()
    if max_weight > 0:
        scale = max_weight / target
        w = w / scale
        b = b / scale
    return w, b

def map_ann_to_snn_pairs(ann_model, snn_model):
    weight_types = (nn.Linear, nn.Conv1d, nn.Conv2d)
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d)
    
    ann_list = list(ann_model.named_modules())
    snn_list = list(snn_model.named_modules())
    
    ann_pairs = []
    for i, (name, m) in enumerate(ann_list):
        if isinstance(m, weight_types):
            bn = None
            if i + 1 < len(ann_list) and isinstance(ann_list[i+1][1], bn_types):
                bn = ann_list[i+1][1]
            ann_pairs.append({'weight_layer': m, 'bn': bn})

    snn_pairs = []
    for i, (name, m) in enumerate(snn_list):
        if isinstance(m, weight_types):
            bn = None
            bn_name = None
            if i + 1 < len(snn_list) and isinstance(snn_list[i+1][1], bn_types):
                bn = snn_list[i+1][1]
                bn_name = snn_list[i+1][0]
            snn_pairs.append({
                'snn_lin': m,
                'snn_bn': bn,
                'snn_bn_name': bn_name
            })
            
    mapping = []
    # Match sequentially, skipping the last classifier layer since it differs in depth
    num_to_transfer = min(len(ann_pairs), len(snn_pairs)) - 1
    
    for i in range(num_to_transfer):
        mapping.append({
            'ann_lin': ann_pairs[i]['weight_layer'],
            'ann_bn': ann_pairs[i]['bn'],
            'snn_lin': snn_pairs[i]['snn_lin'],
            'snn_bn': snn_pairs[i]['snn_bn'],
            'snn_bn_name': snn_pairs[i]['snn_bn_name']
        })
        
    return mapping

def replace_module(model, name, new_module):
    parts = name.split('.')
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)

def transfer_weights_and_fold(ann_model, snn_model):
    """
    Folds ANN BN into Linear, scales, and copies to SNN.
    Removes SNN BN by replacing with Identity.
    """
    mapping = map_ann_to_snn_pairs(ann_model, snn_model)
    
    for item in mapping:
        ann_lin = item['ann_lin']
        ann_bn = item['ann_bn']
        snn_lin = item['snn_lin']
        snn_bn = item['snn_bn']
        snn_bn_name = item['snn_bn_name']
        
        if ann_bn is not None:
             w_folded, b_folded = fold_batchnorm(ann_lin, ann_bn)
        else:
             w_folded = ann_lin.weight.data.clone()
             b_folded = ann_lin.bias.data.clone() if ann_lin.bias is not None else torch.zeros(w_folded.size(0), device=w_folded.device)
             
        # Scale for stability
        w_scaled, b_scaled = apply_weight_scaling(w_folded, b_folded, target=1.0)
        
        # Copy to SNN
        snn_lin.weight.data.copy_(w_scaled)
        if snn_lin.bias is None:
            snn_lin.bias = nn.Parameter(b_scaled)
        else:
            snn_lin.bias.data.copy_(b_scaled)
            
        # Replace SNN BN with Identity since folded
        if snn_bn is not None:
             replace_module(snn_model, snn_bn_name, nn.Identity())

class HookedReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.acts = []
    
    def reset_state(self, batch_size, device=None, collect_spikes=False):
        pass

    def forward(self, x, collect_spikes=False):
        # support same interface as LIFLayer
        self.acts.append(x.detach().cpu())
        return torch.relu(x), None

def set_lif_thresholds(snn_model, dataloader, device, percentile=99.0):
    """
    Sets LIF thresholds based on pre-activation percentiles.
    Passes data through the modified SNN where LIF layers are temporarily ReLUs.
    """
    print("Setting LIF thresholds based on activation statistics...")
    snn_model.eval()
    
    from models.snn_layers import LIFLayer
    
    # Replace LIF with HookedReLU
    lif_replacements = {}
    for name, module in list(snn_model.named_modules()):
        if isinstance(module, LIFLayer):
            hooked = HookedReLU()
            replace_module(snn_model, name, hooked)
            lif_replacements[name] = (module, hooked)
            
    # Run a few batches
    with torch.no_grad():
        for i, (pts, _) in enumerate(dataloader):
            if i >= 5: # 5 batches
                break
            pts = pts.to(device)
            # Use forward_full to just pass data through the hooked ReLU layers
            if hasattr(snn_model, 'forward_full'):
                snn_model.forward_full(pts)
            else:
                snn_model(pts)
                
    # Compute threshold and restore LIF
    for i, (name, (lif, hooked)) in enumerate(lif_replacements.items()):
        if len(hooked.acts) == 0:
            replace_module(snn_model, name, lif)
            continue
            
        # Subsample to compute quantile fast
        all_acts = torch.cat([a.view(-1) for a in hooked.acts])
        if all_acts.numel() > 100000:
            all_acts = all_acts[torch.randperm(all_acts.numel())[:100000]]
            
        threshold = torch.quantile(all_acts.float(), percentile / 100.0).item()
        
        if threshold < 1e-4:
            threshold = 1.0
            
        # Set threshold
        lif.V_th.data.fill_(threshold)
        print(f"Set {name} threshold to {threshold:.4f}")
        
        # Restore LIF
        replace_module(snn_model, name, lif)

def prepare_snn_from_ann(ann_model, snn_model, dataloader, device):
    """
    Executes the entire transfer pipeline.
    """
    print("Folding ANN BN layers, scaling weights, and copying to SNN...")
    transfer_weights_and_fold(ann_model, snn_model)
    set_lif_thresholds(snn_model, dataloader, device)
    print("ANN to SNN transfer complete.")
