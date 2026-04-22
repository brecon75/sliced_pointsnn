import json
import os
import matplotlib.pyplot as plt

def plot_exit_hist(exit_steps, out_dir):
    plt.figure()
    plt.hist(exit_steps, bins=range(1, max(exit_steps)+2), align='left', rwidth=0.8)
    plt.xlabel('Exit Timestep')
    plt.ylabel('Frequency')
    plt.title('Early Exit Histogram')
    plt.grid(axis='y', alpha=0.75)
    plt.savefig(os.path.join(out_dir, "exit_histogram.png"))
    plt.close()

def plot_acc_vs_timestep(ann_slice_accs, snn_slice_accs, out_dir):
    plt.figure()
    x_ann = range(1, len(ann_slice_accs) + 1)
    if ann_slice_accs:
        plt.plot(x_ann, ann_slice_accs, label="ANN", marker="o")
    
    if snn_slice_accs:
         x_snn = range(1, len(snn_slice_accs) + 1)
         plt.plot(x_snn, snn_slice_accs, label="SNN (Slice)", marker="x")

    plt.xlabel('Number of Slices (Timesteps)')
    plt.ylabel('Accuracy')
    plt.title('Accuracy vs. Timestep/Slices')
    plt.legend()
    plt.grid()
    plt.savefig(os.path.join(out_dir, "acc_vs_timestep.png"))
    plt.close()
    
def plot_early_exit_curve(ann_full_acc, snn_slice_acc, out_dir):
    # Plotting early exit accuracy compared to full models
    plt.figure()
    models = ['ANN Full', 'SNN Early Exit']
    accuracies = [ann_full_acc, snn_slice_acc]
    
    plt.bar(models, accuracies, color=['blue', 'orange'])
    plt.ylabel('Accuracy')
    plt.title('Early Exit Accuracy Comparison')
    
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center')
        
    plt.grid(axis='y', alpha=0.75)
    plt.ylim(0, 1.1)
    plt.savefig(os.path.join(out_dir, "early_exit_curve.png"))
    plt.close()

def plot_spike_efficiency(snn_full_spikes, snn_slice_spikes, out_dir):
    plt.figure()
    labels = []
    values = []
    if snn_full_spikes is not None:
        labels.append('SNN Full Spikes')
        values.append(snn_full_spikes)
    
    labels.append('SNN Early Exit Spikes')
    values.append(snn_slice_spikes)
    
    colors = ['red', 'green'] if len(values) == 2 else ['green']
    plt.bar(labels, values, color=colors)
    plt.ylabel('Total Spikes (Average per sample)')
    plt.title('Spike Count Efficiency proxy')
    
    for i, v in enumerate(values):
        plt.text(i, v + (v * 0.01), f"{v:.1f}", ha='center')

    plt.grid(axis='y', alpha=0.75)
    plt.savefig(os.path.join(out_dir, "spike_efficiency.png"))
    plt.close()

def plot_accuracy_comparison(results, out_dir):
    plt.figure()
    
    # We'll plot all final accuracies we have
    names = []
    accs = []
    
    if "ANN_full" in results:
        names.append("ANN Full")
        accs.append(results["ANN_full"]["accuracy"])
        
    if "SNN_full" in results:
        names.append("SNN Full")
        accs.append(results["SNN_full"]["accuracy"])
        
    if "SNN_slice" in results:
        names.append("SNN Early Exit")
        accs.append(results["SNN_slice"]["accuracy"])

    plt.bar(names, accs, color=['blue', 'red', 'orange'])
    plt.ylabel('Accuracy')
    plt.title('Final Accuracy Comparison')
    
    for i, v in enumerate(accs):
        plt.text(i, v + 0.01, f"{v:.4f}", ha='center')

    plt.grid(axis='y', alpha=0.75)
    plt.ylim(0, 1.1)
    plt.savefig(os.path.join(out_dir, "accuracy_comparison.png"))
    plt.close()

def save_results_json(results, out_dir):
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(results, f, indent=4)
