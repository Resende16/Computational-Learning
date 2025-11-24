import os
import random
import string
from datetime import datetime
import matplotlib.pyplot as plt
from .data import *

#--------- --------- ---------
# Generate plots for model evaluation
# Arg is in format: { model_name : ModelResult }
# If more than one model is provided, multiple lines are plotted
#--------- --------- ---------

def generate_plots(results, save_to_file=True):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fig.suptitle(f'Model Performance Across Seasons\nGenerated @ {timestamp}', 
            fontsize=16, fontweight='bold')
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#BC4B51']
    metrics = [
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1 Score'),
        ('roc_auc', 'ROC AUC')
    ]
    
    for idx, (metric_name, title) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        
        for color_idx, (model_name, model_results) in enumerate(results.items()):
            years = [r.year for r in model_results]
            values = [getattr(r, metric_name) for r in model_results]
            
            color = colors[color_idx % len(colors)]
            ax.plot(years, values, marker='o', linewidth=2, markersize=6, 
                   color=color, label=model_name)
        
            for year, value in zip(years, values):
                ax.annotate(f'{value:.2f}', 
                    xy=(year, value),
                    xytext=(0, 8),
                    textcoords='offset points',
                    ha='center',
                    fontsize=10)
        
        ax.set_xlabel('Season', fontsize=12, fontweight='bold')
        ax.set_ylabel(title, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
        ax.legend(loc='best', fontsize=9)
        ax.set_xticks(years)
    
    plt.tight_layout()

    if save_to_file:
        unique_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=5))
        filename = f"out/plot_{unique_id}.png"
        os.makedirs("out", exist_ok=True)
        plt.savefig(filename, dpi=400, bbox_inches='tight')
        print(f"Saved plot to {filename}!")

    return fig
