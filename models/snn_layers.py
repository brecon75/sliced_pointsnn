import torch
import torch.nn as nn

class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = (x > 0).float()
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        grad = 1.0 / (1 + torch.abs(x))**2
        return grad_output * grad

spike_fn = SurrogateSpike.apply

class LIFLayer(nn.Module):
    def __init__(self, in_features, tau=0.9, v_th=1.0):
        super().__init__()
        self.tau = tau
        self.register_parameter("V_th", nn.Parameter(torch.tensor(v_th, dtype=torch.float32)))

        self.register_buffer("mem", None)
        self.register_buffer("spike_count", None)   # only used in inference

    def reset_state(self, batch_size, device=None, collect_spikes=False):
        dev = device if device else self.V_th.device

        # normal membrane reset
        self.mem = torch.zeros(batch_size, device=dev) # will broadcast with input shape during forward

        # only create spike counter if inference requests it
        if collect_spikes:
            self.spike_count = torch.zeros(batch_size, device=dev)
        else:
            self.spike_count = None

    def forward(self, x, collect_spikes=False):
        if self.mem.dim() == 1:
             # handle expanding the reset state to the full batch shape
             self.mem = torch.zeros_like(x)
             if self.spike_count is not None:
                  self.spike_count = torch.zeros_like(x)

        cur = x

        # LIF integration
        self.mem = self.tau * self.mem + cur

        # fire
        spk = spike_fn(self.mem - self.V_th)

        # reset
        self.mem = self.mem * (1 - spk)

        # optional spike counting
        if collect_spikes and (self.spike_count is not None):
            self.spike_count += spk.detach()

        return spk, self.mem
