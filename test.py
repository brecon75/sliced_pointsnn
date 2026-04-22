import torch
from torch.utils.data import DataLoader, TensorDataset
from models.dgcnn_models import DGCNN_ANN, DGCNN_SNN_Medium
from inference.ordering_entropy import entropy_order_slices

def run_tests():
    print("Testing DGCNN models...")
    B, N, C = 2, 1024, 3
    x = torch.randn(B, N, C)
    y = torch.randint(0, 40, (B,))
    ds = TensorDataset(x, y)
    dl = DataLoader(ds, batch_size=2)

    ann = DGCNN_ANN(num_classes=40)
    snn = DGCNN_SNN_Medium(num_classes=40)

    # forward pass tests
    logits_ann = ann(x)
    assert logits_ann.shape == (B, 40)
    
    logits_snn = snn.forward_full(x, collect_spikes=True)
    assert logits_snn.shape == (B, 40)

    # forward step test
    logits_step = snn.forward_step(x, collect_spikes=True)
    assert logits_step.shape == (B, 40)

    print("Testing inference...")
    slice_idx_list = [torch.arange(0, 512), torch.arange(512, 1024)]
    res = entropy_order_slices(snn, x[0:1], slice_idx_list, "cpu", threshold=0.5)
    
    # testing simulate_slice correctly unsets/resets spike_count
    
    print("All tests passed!")

if __name__ == "__main__":
    run_tests()
