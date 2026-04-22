import torch
import argparse
import os

from torch.utils.data import DataLoader
from data.modelnet import ModelNetDataset

from models.dgcnn_models_mini import (
    DGCNN_ANN,
    DGCNN_SNN_Small,
    DGCNN_SNN_Medium,
    DGCNN_SNN_Large
)

from inference.infer import inference_full, inference_slice
from inference.plotting import (
    plot_exit_hist,
    plot_acc_vs_timestep,
    plot_early_exit_curve,
    plot_spike_efficiency,
    plot_accuracy_comparison,
    save_results_json
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["ann", "snn_small", "snn_medium", "snn_large"])
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--data_root", type=str, default="/content/drive/MyDrive/ModelNet40")
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--num_slices", type=int, default=8)
    parser.add_argument("--run_name", type=str, default="evaluation_run")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    
    out_dir = os.path.join(f"/content/drive/MyDrive/purdueproj/{args.model.upper()}", "results", args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Loading {args.model} model...")
    model_map = {
        "ann": DGCNN_ANN,
        "snn_small": DGCNN_SNN_Small,
        "snn_medium": DGCNN_SNN_Medium,
        "snn_large": DGCNN_SNN_Large
    }
        
    model = model_map[args.model](num_classes=40).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True), strict=False)

    print("Loading dataset...")
    ds_test = ModelNetDataset(
        root=args.data_root,
        split="test",
        num_points=args.num_points
    )
    
    kwargs = {'num_workers': 2, 'pin_memory': True} if device == 'cuda' else {}
    test_loader = DataLoader(ds_test, batch_size=1, shuffle=False, **kwargs)
    test_loader_bs1 = DataLoader(ds_test, batch_size=1, shuffle=False, **kwargs)

    results = {}
    is_snn = "snn" in args.model

    print(f"\n--- Running Inference Full ---")
    full_acc, avg_spikes = inference_full(model, test_loader, device)
    results["full"] = {
        "accuracy": full_acc,
        "avg_spikes": avg_spikes
    }
    print(f"Full -> Acc: {full_acc:.4f}, Spikes: {avg_spikes:.1f}")

    print(f"\n--- Running Inference Slice ---")
    slice_acc, avg_exit, slice_spikes, exit_steps, acc_vs_time = inference_slice(
        model, test_loader_bs1, args.num_slices, device
    )
    results["slice"] = {
        "accuracy": slice_acc,
        "avg_exit_step": avg_exit,
        "avg_spikes": slice_spikes,
        "exit_histogram": {str(k): exit_steps.count(k) for k in set(exit_steps)}
    }
    if not is_snn:
        results["slice"]["accuracy_vs_time"] = acc_vs_time

    print(f"Slice -> Acc: {slice_acc:.4f}, Avg Exit: {avg_exit:.2f}, Spikes: {slice_spikes:.1f}")

    print("\n--- Generating Plots ---")
    save_results_json(results, out_dir)
    
    if is_snn:
        plot_exit_hist(exit_steps, out_dir)
        plot_spike_efficiency(avg_spikes, slice_spikes, out_dir)
    else:
        plot_acc_vs_timestep(acc_vs_time, [], out_dir)
    
    plot_early_exit_curve(full_acc, slice_acc, out_dir)

    print(f"\nAll results saved to {out_dir}/")

if __name__ == "__main__":
    main()
