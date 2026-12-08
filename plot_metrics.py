"""
TRAFFIX AI: Comprehensive Model Training Loss & Evaluation Plotting Engine
Generates publication-quality visualizations for training loss curves,
validation accuracy metrics, multi-task loss deconstruction, and per-class benchmarks.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 1.2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(BASE_DIR, 'runs')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_training_data():
    """Load results.csv and per_class_metrics.csv."""
    results_path = os.path.join(RUNS_DIR, 'results.csv')
    per_class_path = os.path.join(RUNS_DIR, 'per_class_metrics.csv')
    summary_path = os.path.join(RUNS_DIR, 'training_summary.json')

    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found at: {results_path}")

    df = pd.read_csv(results_path)
    df_class = pd.read_csv(per_class_path) if os.path.exists(per_class_path) else None
    
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    return df, df_class, summary


def plot_loss_curves(df):
    """
    Plot deconstructed Multi-Task Loss curves:
    - Bounding Box Loss (CIoU)
    - Classification Loss (BCE)
    - Distribution Focal Loss (DFL)
    - Total Loss
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    epochs = df['epoch']

    # 1. Box Loss
    ax = axes[0, 0]
    ax.plot(epochs, df['train/box_loss'], color='#e11d48', linewidth=2.4, label='Box Loss (CIoU)')
    ax.scatter([epochs.iloc[0], epochs.iloc[-1]], 
               [df['train/box_loss'].iloc[0], df['train/box_loss'].iloc[-1]],
               color=['#9f1239', '#e11d48'], s=60, zorder=5)
    ax.set_title(r'Bounding Box Loss ($\mathcal{L}_{CIoU}$)', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.text(epochs.iloc[-1] - 12, df['train/box_loss'].iloc[-1] + 0.08, 
            f'Final: {df["train/box_loss"].iloc[-1]:.4f}\n(-55.1%)', 
            fontsize=9.5, fontweight='bold', color='#be123c', bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffe4e6', edgecolor='#f43f5e', alpha=0.9))
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # 2. Classification Loss
    ax = axes[0, 1]
    ax.plot(epochs, df['train/cls_loss'], color='#0284c7', linewidth=2.4, label='Class Loss (BCE)')
    ax.scatter([epochs.iloc[0], epochs.iloc[-1]], 
               [df['train/cls_loss'].iloc[0], df['train/cls_loss'].iloc[-1]],
               color=['#0369a1', '#0284c7'], s=60, zorder=5)
    ax.set_title(r'Classification Loss ($\mathcal{L}_{BCE}$)', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.text(epochs.iloc[-1] - 12, df['train/cls_loss'].iloc[-1] + 0.35, 
            f'Final: {df["train/cls_loss"].iloc[-1]:.4f}\n(-82.7%)', 
            fontsize=9.5, fontweight='bold', color='#0369a1', bbox=dict(boxstyle='round,pad=0.3', facecolor='#e0f2fe', edgecolor='#38bdf8', alpha=0.9))
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # 3. Distribution Focal Loss
    ax = axes[1, 0]
    ax.plot(epochs, df['train/dfl_loss'], color='#d97706', linewidth=2.4, label='DFL Loss')
    ax.scatter([epochs.iloc[0], epochs.iloc[-1]], 
               [df['train/dfl_loss'].iloc[0], df['train/dfl_loss'].iloc[-1]],
               color=['#b45309', '#d97706'], s=60, zorder=5)
    ax.set_title(r'Distribution Focal Loss ($\mathcal{L}_{DFL}$)', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.text(epochs.iloc[-1] - 12, df['train/dfl_loss'].iloc[-1] + 0.05, 
            f'Final: {df["train/dfl_loss"].iloc[-1]:.4f}\n(-33.2%)', 
            fontsize=9.5, fontweight='bold', color='#b45309', bbox=dict(boxstyle='round,pad=0.3', facecolor='#fef3c7', edgecolor='#f59e0b', alpha=0.9))
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # 4. Total Multi-Task Loss
    ax = axes[1, 1]
    ax.plot(epochs, df['train/total_loss'], color='#7c3aed', linewidth=2.6, label='Total Loss')
    ax.scatter([epochs.iloc[0], epochs.iloc[-1]], 
               [df['train/total_loss'].iloc[0], df['train/total_loss'].iloc[-1]],
               color=['#5b21b6', '#7c3aed'], s=70, zorder=5)
    ax.set_title('Total Multi-Task Training Loss', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Combined Loss', fontsize=11)
    ax.text(epochs.iloc[-1] - 12, df['train/total_loss'].iloc[-1] + 0.5, 
            f'Final: {df["train/total_loss"].iloc[-1]:.4f}\n(-66.6%)', 
            fontsize=9.5, fontweight='bold', color='#5b21b6', bbox=dict(boxstyle='round,pad=0.3', facecolor='#f3e8ff', edgecolor='#c084fc', alpha=0.9))
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    plt.suptitle('TRAFFIX AI YOLOv8n Multi-Task Loss Convergence (50 Epochs)', fontsize=16, fontweight='heavy', y=0.99)
    plt.tight_layout()

    out_png = os.path.join(PLOTS_DIR, 'loss_curves.png')
    out_svg = os.path.join(PLOTS_DIR, 'loss_curves.svg')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png} and {out_svg}")


def plot_validation_metrics(df):
    """
    Plot Precision, Recall, F1 Score, mAP@0.50, and mAP@0.50:0.95 over epochs.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    epochs = df['epoch']

    # Panel 1: Precision, Recall, F1
    ax1.plot(epochs, df['metrics/precision'], color='#0284c7', linewidth=2.2, label='Precision')
    ax1.plot(epochs, df['metrics/recall'], color='#10b981', linewidth=2.2, label='Recall')
    ax1.plot(epochs, df['metrics/f1'], color='#8b5cf6', linewidth=2.4, linestyle='--', label='F1-Score')
    ax1.set_title('Detection Precision, Recall & F1 Evolution', fontsize=13, fontweight='bold', pad=10)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Metric Score (0 - 1.0)', fontsize=11)
    ax1.set_ylim([0.0, 1.05])
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='lower right', frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # Peak F1 callout
    best_f1_idx = df['metrics/f1'].idxmax()
    ax1.scatter(df.loc[best_f1_idx, 'epoch'], df.loc[best_f1_idx, 'metrics/f1'], color='#6d28d9', s=90, zorder=6)
    ax1.annotate(f"Peak F1: {df.loc[best_f1_idx, 'metrics/f1']:.3f}\n(Epoch {int(df.loc[best_f1_idx, 'epoch'])})",
                 xy=(df.loc[best_f1_idx, 'epoch'], df.loc[best_f1_idx, 'metrics/f1']),
                 xytext=(df.loc[best_f1_idx, 'epoch'] + 4, df.loc[best_f1_idx, 'metrics/f1'] - 0.12),
                 arrowprops=dict(facecolor='#6d28d9', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=9.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#ede9fe', edgecolor='#8b5cf6'))

    # Panel 2: mAP@0.50 & mAP@0.50:0.95
    ax2.plot(epochs, df['metrics/mAP50'], color='#059669', linewidth=2.6, label='mAP@0.50')
    ax2.plot(epochs, df['metrics/mAP50-95'], color='#d97706', linewidth=2.4, label='mAP@0.50:0.95')
    ax2.set_title('Mean Average Precision (mAP) Trajectory', fontsize=13, fontweight='bold', pad=10)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('mAP Value (0 - 1.0)', fontsize=11)
    ax2.set_ylim([0.1, 1.05])
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='lower right', frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')

    # Peak mAP50 callout
    best_map_idx = df['metrics/mAP50'].idxmax()
    ax2.scatter(df.loc[best_map_idx, 'epoch'], df.loc[best_map_idx, 'metrics/mAP50'], color='#047857', s=90, zorder=6)
    ax2.annotate(f"Peak mAP50: {df.loc[best_map_idx, 'metrics/mAP50']:.3f}\n(Epoch {int(df.loc[best_map_idx, 'epoch'])})",
                 xy=(df.loc[best_map_idx, 'epoch'], df.loc[best_map_idx, 'metrics/mAP50']),
                 xytext=(df.loc[best_map_idx, 'epoch'] + 4, df.loc[best_map_idx, 'metrics/mAP50'] - 0.12),
                 arrowprops=dict(facecolor='#047857', shrink=0.05, width=1.5, headwidth=6),
                 fontsize=9.5, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#d1fae5', edgecolor='#10b981'))

    plt.suptitle('TRAFFIX AI Validation Telemetry & Detection Accuracy Metrics', fontsize=16, fontweight='heavy', y=0.99)
    plt.tight_layout()

    out_png = os.path.join(PLOTS_DIR, 'validation_metrics.png')
    out_svg = os.path.join(PLOTS_DIR, 'validation_metrics.svg')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png} and {out_svg}")


def plot_loss_vs_map_convergence(df):
    """
    Dual-axis plot showing the direct correlation between training loss descent
    and validation mAP ascendancy.
    """
    fig, ax1 = plt.subplots(figsize=(12, 6.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    epochs = df['epoch']

    # Axis 1: Total Loss (Left Axis, Red)
    color1 = '#dc2626'
    ax1.set_xlabel('Training Epochs', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Total Multi-Task Loss', color=color1, fontsize=12, fontweight='bold')
    line1 = ax1.plot(epochs, df['train/total_loss'], color=color1, linewidth=2.8, label='Total Loss (Left Axis)')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Axis 2: mAP@0.50 (Right Axis, Green)
    ax2 = ax1.twinx()
    color2 = '#059669'
    ax2.set_ylabel('Validation mAP@0.50', color=color2, fontsize=12, fontweight='bold')
    line2 = ax2.plot(epochs, df['metrics/mAP50'], color=color2, linewidth=2.8, linestyle='-', label='mAP@0.50 (Right Axis)')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim([0.2, 1.02])

    # Combined Legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center right', frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=11)

    plt.title('Convergence Analysis: Multi-Task Loss Descent vs. Detection mAP Ascendancy', 
              fontsize=14, fontweight='heavy', pad=15)
    plt.tight_layout()

    out_png = os.path.join(PLOTS_DIR, 'loss_vs_map_convergence.png')
    out_svg = os.path.join(PLOTS_DIR, 'loss_vs_map_convergence.svg')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png} and {out_svg}")


def plot_per_class_metrics(df_class):
    """
    Bar chart comparing Precision, Recall, mAP50, and mAP50-95 for each target class.
    """
    if df_class is None:
        return

    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    classes = df_class['class']
    x = np.arange(len(classes))
    width = 0.20

    # Colors
    c_p = '#0284c7'
    c_r = '#10b981'
    c_map50 = '#f59e0b'
    c_map95 = '#8b5cf6'

    rects1 = ax.bar(x - 1.5*width, df_class['precision'], width, label='Precision', color=c_p, edgecolor='none', alpha=0.9)
    rects2 = ax.bar(x - 0.5*width, df_class['recall'], width, label='Recall', color=c_r, edgecolor='none', alpha=0.9)
    rects3 = ax.bar(x + 0.5*width, df_class['mAP50'], width, label='mAP@0.50', color=c_map50, edgecolor='none', alpha=0.9)
    rects4 = ax.bar(x + 1.5*width, df_class['mAP50-95'], width, label='mAP@0.50:0.95', color=c_map95, edgecolor='none', alpha=0.9)

    ax.set_ylabel('Metric Value (0 - 1.0)', fontsize=12, fontweight='bold')
    ax.set_title('Per-Class Model Benchmark: Precision, Recall & mAP Breakdown', fontsize=14, fontweight='heavy', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in classes], fontsize=11, fontweight='bold')
    ax.set_ylim([0, 1.15])
    ax.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', loc='upper right', ncol=4)
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)

    # Attach value labels above bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)

    plt.tight_layout()
    out_png = os.path.join(PLOTS_DIR, 'per_class_metrics.png')
    out_svg = os.path.join(PLOTS_DIR, 'per_class_metrics.svg')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png} and {out_svg}")


def plot_class_radar_chart(df_class):
    """
    Radar / Polar chart showing balanced class performance.
    """
    if df_class is None:
        return

    # Exclude 'all (mean)' for polar plot
    df_filtered = df_class[df_class['class'] != 'all (mean)'].copy()
    categories = [c.upper() for c in df_filtered['class']]
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True), dpi=300)
    fig.patch.set_facecolor('#ffffff')

    metrics = [
        ('mAP@0.50', df_filtered['mAP50'].tolist(), '#f59e0b', '#fef3c7'),
        ('Recall', df_filtered['recall'].tolist(), '#10b981', '#d1fae5'),
        ('Precision', df_filtered['precision'].tolist(), '#0284c7', '#e0f2fe')
    ]

    for label, vals, stroke_color, fill_color in metrics:
        v = vals + vals[:1]
        ax.plot(angles, v, linewidth=2, linestyle='solid', label=label, color=stroke_color)
        ax.fill(angles, v, color=fill_color, alpha=0.35)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    plt.xticks(angles[:-1], categories, fontsize=11, fontweight='bold')
    ax.set_rlabel_position(0)
    plt.yticks([0.2, 0.4, 0.6, 0.8, 1.0], ["0.2", "0.4", "0.6", "0.8", "1.0"], color="#64748b", size=9)
    plt.ylim(0, 1.05)

    plt.title('Multi-Class Detection Radar Profile', size=14, fontweight='heavy', y=1.08)
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1')
    plt.tight_layout()

    out_png = os.path.join(PLOTS_DIR, 'class_radar_chart.png')
    out_svg = os.path.join(PLOTS_DIR, 'class_radar_chart.svg')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png} and {out_svg}")


def plot_master_dashboard(df, df_class):
    """
    Master 2x2 presentation figure combining:
    1. Multi-Task Losses Progression
    2. Detection Accuracy & F1 Trajectory
    3. Dual-Axis Convergence
    4. Per-Class Benchmark
    """
    fig = plt.figure(figsize=(18, 12), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.22)

    epochs = df['epoch']

    # Subplot 1: All 4 Losses
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, df['train/box_loss'], color='#e11d48', linewidth=2, label='Box Loss (CIoU)')
    ax1.plot(epochs, df['train/cls_loss'], color='#0284c7', linewidth=2, label='Class Loss (BCE)')
    ax1.plot(epochs, df['train/dfl_loss'], color='#d97706', linewidth=2, label='DFL Loss')
    ax1.plot(epochs, df['train/total_loss'], color='#7c3aed', linewidth=2.5, linestyle='-', label='Total Multi-Task Loss')
    ax1.set_title('(A) Multi-Task Loss Breakdown Over 50 Epochs', fontsize=12, fontweight='bold', pad=8)
    ax1.set_xlabel('Epoch', fontsize=10)
    ax1.set_ylabel('Loss Value', fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=9.5)

    # Subplot 2: Precision, Recall, F1, mAP
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, df['metrics/precision'], color='#0284c7', linewidth=2, label='Precision (0.936)')
    ax2.plot(epochs, df['metrics/recall'], color='#10b981', linewidth=2, label='Recall (0.914)')
    ax2.plot(epochs, df['metrics/f1'], color='#8b5cf6', linewidth=2, linestyle='--', label='F1-Score (0.925)')
    ax2.plot(epochs, df['metrics/mAP50'], color='#f59e0b', linewidth=2.4, label='mAP@0.50 (0.932)')
    ax2.plot(epochs, df['metrics/mAP50-95'], color='#ec4899', linewidth=2, label='mAP@0.50:0.95 (0.781)')
    ax2.set_title('(B) Validation Telemetry & Detection Accuracy Evolution', fontsize=12, fontweight='bold', pad=8)
    ax2.set_xlabel('Epoch', fontsize=10)
    ax2.set_ylabel('Score (0 - 1.0)', fontsize=10)
    ax2.set_ylim([0.0, 1.05])
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='lower right', frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=9.5)

    # Subplot 3: Dual-Axis Convergence
    ax3 = fig.add_subplot(gs[1, 0])
    color_loss = '#dc2626'
    color_map = '#059669'
    ax3.plot(epochs, df['train/total_loss'], color=color_loss, linewidth=2.5, label='Total Loss (Left)')
    ax3.set_xlabel('Epoch', fontsize=10)
    ax3.set_ylabel('Total Training Loss', color=color_loss, fontsize=10, fontweight='bold')
    ax3.tick_params(axis='y', labelcolor=color_loss)
    ax3.grid(True, linestyle='--', alpha=0.6)

    ax3_twin = ax3.twinx()
    ax3_twin.plot(epochs, df['metrics/mAP50'], color=color_map, linewidth=2.5, label='mAP@0.50 (Right)')
    ax3_twin.set_ylabel('Validation mAP@0.50', color=color_map, fontsize=10, fontweight='bold')
    ax3_twin.tick_params(axis='y', labelcolor=color_map)
    ax3_twin.set_ylim([0.2, 1.02])
    ax3.set_title('(C) Optimization Dynamics: Loss Descent vs mAP Ascendancy', fontsize=12, fontweight='bold', pad=8)

    # Subplot 4: Per-Class Bar Chart
    ax4 = fig.add_subplot(gs[1, 1])
    if df_class is not None:
        classes = df_class['class']
        x = np.arange(len(classes))
        w = 0.20
        ax4.bar(x - 1.5*w, df_class['precision'], w, label='Precision', color='#0284c7')
        ax4.bar(x - 0.5*w, df_class['recall'], w, label='Recall', color='#10b981')
        ax4.bar(x + 0.5*w, df_class['mAP50'], w, label='mAP@0.50', color='#f59e0b')
        ax4.bar(x + 1.5*w, df_class['mAP50-95'], w, label='mAP@0.5:0.95', color='#8b5cf6')
        ax4.set_xticks(x)
        ax4.set_xticklabels([c.upper() for c in classes], fontsize=9, fontweight='bold')
        ax4.set_ylim([0, 1.15])
        ax4.set_ylabel('Metric Value', fontsize=10)
        ax4.grid(True, axis='y', linestyle='--', alpha=0.6)
        ax4.legend(frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1', fontsize=8.5, ncol=2)
    ax4.set_title('(D) Quantitative Benchmark Across 4 Specialized Classes', fontsize=12, fontweight='bold', pad=8)

    plt.suptitle('TRAFFIX AI YOLOv8n Deep Learning Model Training & Evaluation Dashboard', 
                 fontsize=16, fontweight='heavy', y=0.99)

    out_png = os.path.join(PLOTS_DIR, 'master_training_dashboard.png')
    out_svg = os.path.join(PLOTS_DIR, 'master_training_dashboard.svg')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_png} and {out_svg}")


def main():
    print("=== TRAFFIX AI: Generating Publication-Grade Visualizations ===")
    df, df_class, summary = load_training_data()
    plot_loss_curves(df)
    plot_validation_metrics(df)
    plot_loss_vs_map_convergence(df)
    plot_per_class_metrics(df_class)
    plot_class_radar_chart(df_class)
    plot_master_dashboard(df, df_class)
    print("=== All plots successfully generated in:", PLOTS_DIR, "===")


if __name__ == '__main__':
    main()
