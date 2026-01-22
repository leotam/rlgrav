#!/usr/bin/env python
"""
Publication Figure Generator for Sparse SYK Chaos Paper
(PRB-ready version with referee-safe language)

Generates 5 figures:
1. Discovery Threshold (Gap ratio vs Terms)
2. Structure vs Success (Topology comparison - control study)
3. Parity Auditing Method (Global vs Sector)
4. Ergodicity Proof (PR spectrum - ETH verification)
5. Learning Rate Analysis (LR schedule comparison)
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Publication-quality settings with colorblind-friendly palette
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# Colorblind-friendly palette (teal/orange instead of green/red)
COLORS = {
    'success': '#009E73',      # Teal (colorblind-safe green)
    'failure': '#D55E00',      # Orange (colorblind-safe red)
    'goe_ref': '#0072B2',      # Blue
    'poisson_ref': '#E69F00',  # Yellow-orange
    'neutral': '#999999',      # Gray
}

OUTPUT_DIR = "figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def figure1_discovery_threshold():
    """
    Figure 1: Discovery Threshold in Sparse SYK-24 Models
    Parity Gap Ratio vs Terms - empirical phase structure
    """
    print("Generating Figure 1: Discovery Threshold...")
    
    # Data from experiments
    data = {
        # Successes
        'M12_cosine': {'M': 12, 'r': 0.549, 'success': True},
        'seed1024': {'M': 13, 'r': 0.502, 'success': True},
        'M18_constant': {'M': 25, 'r': 0.521, 'success': True},
        # Failures
        'seed42': {'M': 16, 'r': 0.438, 'success': False},
        'seed123': {'M': 15, 'r': 0.420, 'success': False},
        'seed456': {'M': 16, 'r': 0.130, 'success': False},
        'seed789': {'M': 13, 'r': 0.364, 'success': False},
        'M14_SARL': {'M': 14, 'r': 0.327, 'success': False},
        'M16_SARL': {'M': 18, 'r': 0.445, 'success': False},
        'M18_SARL': {'M': 19, 'r': 0.023, 'success': False},
        'M18_warmup': {'M': 19, 'r': 0.416, 'success': False},
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot successes (stars for distinction in grayscale)
    success_M = [d['M'] for d in data.values() if d['success']]
    success_r = [d['r'] for d in data.values() if d['success']]
    ax.scatter(success_M, success_r, c=COLORS['success'], s=250, marker='*', 
              label='GOE-like (⟨r⟩ > 0.50)', zorder=5, edgecolors='black', linewidths=0.8)
    
    # Plot failures (squares for grayscale distinction)
    fail_M = [d['M'] for d in data.values() if not d['success']]
    fail_r = [d['r'] for d in data.values() if not d['success']]
    ax.scatter(fail_M, fail_r, c=COLORS['failure'], s=80, marker='s', 
              label='Integrable (⟨r⟩ < 0.50)', zorder=4, alpha=0.8, edgecolors='black', linewidths=0.5)
    
    # Reference lines (consistent styling)
    ax.axhline(y=0.53, color=COLORS['goe_ref'], linestyle='--', linewidth=2, 
              label='GOE reference (⟨r⟩ ≈ 0.53)', alpha=0.9)
    ax.axhline(y=0.386, color=COLORS['poisson_ref'], linestyle=':', linewidth=2, 
              label='Poisson reference (⟨r⟩ ≈ 0.39)', alpha=0.9)
    ax.axhline(y=0.50, color=COLORS['neutral'], linestyle='-', linewidth=1, alpha=0.5)
    
    # Annotate regions (neutral empirical language)
    ax.axvspan(10, 15, alpha=0.12, color='gold', label='Ultra-sparse regime (M ≈ 12–13)')
    ax.axvspan(23, 30, alpha=0.12, color=COLORS['success'], label='Systematic regime (M ≥ 25)')
    
    # Annotate key points
    ax.annotate('M=12\n⟨r⟩=0.549', xy=(12, 0.549), xytext=(9, 0.59),
               fontsize=9, ha='center',
               arrowprops=dict(arrowstyle='->', color=COLORS['success'], lw=1.5))
    ax.annotate('M=25\n⟨r⟩=0.521', xy=(25, 0.521), xytext=(27.5, 0.56),
               fontsize=9, ha='center',
               arrowprops=dict(arrowstyle='->', color=COLORS['success'], lw=1.5))
    
    ax.set_xlabel('Number of 4-body Terms (M)')
    ax.set_ylabel('Parity-Sector Gap Ratio ⟨r⟩')
    ax.set_title('Discovery Threshold in Sparse SYK-24 Models')
    ax.set_xlim(10, 30)
    ax.set_ylim(0, 0.65)
    ax.legend(loc='lower right', ncol=2, fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig1_discovery_threshold.png')
    plt.savefig(f'{OUTPUT_DIR}/fig1_discovery_threshold.pdf')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/fig1_discovery_threshold.png")


def figure2_structure_vs_success():
    """
    Figure 2: Similar Topological Structure in Chaotic and Integrable Solutions
    Control study showing topology alone does not predict chaos
    """
    print("Generating Figure 2: Structure vs Success...")
    
    try:
        import networkx as nx
    except ImportError:
        print("  ERROR: networkx required")
        return
    
    def load_and_build_graph(pkl_path):
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        terms = data['terms']
        G = nx.Graph()
        for term in terms:
            for i in range(len(term)):
                for j in range(i+1, len(term)):
                    if G.has_edge(term[i], term[j]):
                        G[term[i]][term[j]]['weight'] += 1
                    else:
                        G.add_edge(term[i], term[j], weight=1)
        return G, data
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Success: M12_cosine
    try:
        G_success, data_success = load_and_build_graph('training_runs/run_gpu1_cosine_gpu/rl_best_hamiltonian.pkl')
        ax = axes[0]
        pos = nx.spring_layout(G_success, seed=42)
        degrees = dict(G_success.degree())
        node_colors = [degrees[n] for n in G_success.nodes()]
        nx.draw(G_success, pos, ax=ax, node_color=node_colors, cmap=plt.cm.Greens,
               node_size=400, with_labels=True, font_size=8, font_weight='bold',
               edge_color='gray', width=1.5)
        diameter = nx.diameter(G_success)
        clustering = nx.average_clustering(G_success)
        ax.set_title(f'(a) GOE-like: M=12, ⟨r⟩=0.549\nHub-Spoke, Core-Periphery\nDiameter={diameter}, Clustering={clustering:.2f}', 
                    fontsize=11, color=COLORS['success'])
    except Exception as e:
        axes[0].text(0.5, 0.5, f'Error: {e}', ha='center', va='center', transform=axes[0].transAxes)
    
    # Failure: M14_SARL
    try:
        G_fail, data_fail = load_and_build_graph('ablation_runs/threshold_N24_M14_SARL/rl_best_hamiltonian.pkl')
        ax = axes[1]
        pos = nx.spring_layout(G_fail, seed=42)
        degrees = dict(G_fail.degree())
        node_colors = [degrees[n] for n in G_fail.nodes()]
        nx.draw(G_fail, pos, ax=ax, node_color=node_colors, cmap=plt.cm.Oranges,
               node_size=400, with_labels=True, font_size=8, font_weight='bold',
               edge_color='gray', width=1.5)
        diameter = nx.diameter(G_fail)
        clustering = nx.average_clustering(G_fail)
        ax.set_title(f'(b) Integrable: M=14, ⟨r⟩=0.327\nHub-Spoke, Core-Periphery\nDiameter={diameter}, Clustering={clustering:.2f}', 
                    fontsize=11, color=COLORS['failure'])
    except Exception as e:
        axes[1].text(0.5, 0.5, f'Error: {e}', ha='center', va='center', transform=axes[1].transAxes)
    
    fig.suptitle('Similar Topological Structure in Chaotic and Integrable Solutions', 
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(f'{OUTPUT_DIR}/fig2_structure_vs_success.png')
    plt.savefig(f'{OUTPUT_DIR}/fig2_structure_vs_success.pdf')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/fig2_structure_vs_success.png")


def figure3_parity_auditing():
    """
    Figure 3: Parity-Sector Analysis is Essential
    Global vs Sector gap ratio comparison
    """
    print("Generating Figure 3: Parity Auditing Method...")
    
    # Data: Global r vs Parity r
    data = {
        'M12_cosine': {'global': 0.549, 'parity': 0.549, 'success': True},
        'M18_constant': {'global': 0.403, 'parity': 0.521, 'success': True},
        'seed1024': {'global': 0.472, 'parity': 0.502, 'success': True},
        'M16_SARL': {'global': 0.476, 'parity': 0.445, 'success': False},
        'M18_warmup': {'global': 0.416, 'parity': 0.416, 'success': False},
    }
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    names = list(data.keys())
    x = np.arange(len(names))
    width = 0.35
    
    global_vals = [data[n]['global'] for n in names]
    parity_vals = [data[n]['parity'] for n in names]
    
    # Colorblind-friendly colors
    bars1 = ax.bar(x - width/2, global_vals, width, label='Global ⟨r⟩', 
                   color='lightsteelblue', edgecolor=COLORS['goe_ref'], linewidth=1.5)
    bars2 = ax.bar(x + width/2, parity_vals, width, label='Parity-Sector ⟨r⟩',
                   color=[COLORS['success'] if data[n]['success'] else COLORS['failure'] for n in names],
                   edgecolor='black', linewidth=1, alpha=0.8)
    
    ax.axhline(y=0.50, color=COLORS['neutral'], linestyle='--', linewidth=2, 
              label='⟨r⟩ = 0.50 guide')
    ax.axhline(y=0.53, color=COLORS['goe_ref'], linestyle=':', linewidth=1.5, 
              label='GOE reference', alpha=0.8)
    
    # Neutral annotation for M18_constant case
    ax.annotate('Global ⟨r⟩ < 0.5 despite\nparity-sector ⟨r⟩ > 0.5', 
               xy=(1 - width/2, 0.403), xytext=(0.2, 0.32), fontsize=9,
               arrowprops=dict(arrowstyle='->', color=COLORS['failure'], lw=1.5))
    
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylabel('Gap Ratio ⟨r⟩')
    ax.set_title('Parity-Sector Analysis Reveals Hidden GOE Behavior')
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 0.65)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/fig3_parity_auditing.png')
    plt.savefig(f'{OUTPUT_DIR}/fig3_parity_auditing.pdf')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/fig3_parity_auditing.png")


def figure4_ergodicity():
    """
    Figure 4: Eigenstate Thermalization Hypothesis (ETH) Verification
    Participation Ratio across spectrum for M=25 winner
    """
    print("Generating Figure 4: Ergodicity Proof...")
    
    # Load PR analysis results
    pkl_path = 'audit_results/pr_spectrum_analysis/pr_spectrum_analysis.pkl'
    
    try:
        with open(pkl_path, 'rb') as f:
            pr_data = pickle.load(f)
    except:
        print(f"  ERROR: Could not load {pkl_path}")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Find M18_constant data
    m18_data = None
    for r in pr_data:
        if 'M18' in r['name'] or 'Constant' in r['name']:
            m18_data = r
            break
    
    if m18_data is None:
        m18_data = pr_data[1] if len(pr_data) > 1 else pr_data[0]
    
    mean_pr = np.mean(m18_data['normalized_pr'])
    goe_pred = 1/3
    
    # Plot (a): PR vs Energy
    ax = axes[0]
    ax.scatter(m18_data['eigenvalues'], m18_data['normalized_pr'], 
              alpha=0.3, s=3, c=COLORS['goe_ref'])
    ax.axhline(y=mean_pr, color=COLORS['failure'], 
              linestyle='--', linewidth=2, label=f'Mean = {mean_pr:.3f}')
    ax.axhline(y=goe_pred, color=COLORS['success'], linestyle=':', linewidth=2, 
              label=f'GOE prediction = {goe_pred:.3f}')
    ax.set_xlabel('Energy E')
    ax.set_ylabel('Normalized PR (PR/dim)')
    ax.set_title('(a) PR vs Energy: Approximately Uniform')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Plot (b): PR histogram
    ax = axes[1]
    ax.hist(m18_data['normalized_pr'], bins=40, density=True, alpha=0.7, 
           color=COLORS['goe_ref'], edgecolor='darkblue')
    ax.axvline(x=mean_pr, color=COLORS['failure'], 
              linestyle='--', linewidth=2, label=f'Mean = {mean_pr:.3f}')
    ax.axvline(x=goe_pred, color=COLORS['success'], linestyle=':', linewidth=2, 
              label=f'GOE prediction = {goe_pred:.3f}')
    ax.set_xlabel('Normalized PR (PR/dim)')
    ax.set_ylabel('Probability Density')
    ax.set_title('(b) PR Distribution: ETH-like Delocalization')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    
    fig.suptitle('ETH Verification: Eigenstates Are Delocalized (Not MBL)', 
                fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(f'{OUTPUT_DIR}/fig4_ergodicity.png')
    plt.savefig(f'{OUTPUT_DIR}/fig4_ergodicity.pdf')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/fig4_ergodicity.png")


def figure5_lr_analysis():
    """
    Figure 5: Learning Rate Schedule Analysis
    Comparison of LR schedules for chaos discovery
    """
    print("Generating Figure 5: Learning Rate Analysis...")
    
    # Data from LR comparison runs
    data = {
        'Constant': {'r': 0.521, 'terms': 25, 'success': True},
        'Cosine': {'r': 0.463, 'terms': 26, 'success': False},
        'Warmup-Decay': {'r': 0.416, 'terms': 19, 'success': False},
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Panel (a): Gap ratio comparison
    ax = axes[0]
    names = list(data.keys())
    r_vals = [data[n]['r'] for n in names]
    colors = [COLORS['success'] if data[n]['success'] else COLORS['failure'] for n in names]
    
    bars = ax.bar(names, r_vals, color=colors, edgecolor='black', linewidth=1.5, alpha=0.85)
    ax.axhline(y=0.50, color=COLORS['neutral'], linestyle='--', linewidth=2, 
              label='⟨r⟩ = 0.50 guide')
    ax.axhline(y=0.53, color=COLORS['goe_ref'], linestyle=':', linewidth=1.5, 
              label='GOE reference', alpha=0.8)
    
    ax.set_ylabel('Best Parity-Sector ⟨r⟩ Achieved')
    ax.set_title('(a) Chaos Discovery by LR Schedule')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 0.65)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, r_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015, 
               f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Panel (b): LR schedule curves
    ax = axes[1]
    t = np.linspace(0, 1, 100)
    
    # LR curves
    constant_lr = np.ones_like(t) * 0.5
    cosine_lr = 0.5 * (1 + np.cos(np.pi * t)) / 2
    warmup_lr = np.concatenate([np.linspace(0, 0.5, 20), 0.5 * np.exp(-3*(t[20:] - 0.2))])
    
    ax.plot(t, constant_lr, color=COLORS['success'], linestyle='-', linewidth=2.5, 
           label='Constant (GOE achieved)')
    ax.plot(t, cosine_lr, color=COLORS['goe_ref'], linestyle='--', linewidth=2, 
           label='Cosine')
    ax.plot(t, warmup_lr, color=COLORS['failure'], linestyle=':', linewidth=2, 
           label='Warmup-Decay')
    
    ax.set_xlabel('Training Progress')
    ax.set_ylabel('Learning Rate (normalized)')
    ax.set_title('(b) LR Schedule Comparison')
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.65)
    ax.grid(True, alpha=0.3)
    
    # Annotation with formal wording
    ax.annotate('Constant LR maintains\nexploration throughout training', 
               xy=(0.5, 0.5), xytext=(0.65, 0.55),
               fontsize=9, ha='center',
               arrowprops=dict(arrowstyle='->', color=COLORS['success'], lw=1.5))
    
    fig.suptitle('Learning Rate Schedule Analysis', fontsize=13, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(f'{OUTPUT_DIR}/fig5_lr_analysis.png')
    plt.savefig(f'{OUTPUT_DIR}/fig5_lr_analysis.pdf')
    plt.close()
    print(f"  Saved: {OUTPUT_DIR}/fig5_lr_analysis.png")


def main():
    print("=" * 60)
    print("GENERATING PUBLICATION FIGURES (PRB-ready)")
    print("=" * 60)
    
    figure1_discovery_threshold()
    figure2_structure_vs_success()
    figure3_parity_auditing()
    figure4_ergodicity()
    figure5_lr_analysis()
    
    print("\n" + "=" * 60)
    print("ALL FIGURES GENERATED")
    print(f"Output directory: {OUTPUT_DIR}/")
    print("=" * 60)
    
    # List generated files
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.startswith('fig'):
            print(f"  {f}")


if __name__ == "__main__":
    main()
