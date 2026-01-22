#!/usr/bin/env python
"""
SARL Exploration Mechanism Figure (Methods Section)
Refined for better spacing and visual clarity.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import os

# Create output directory if it doesn't exist
os.makedirs("figures", exist_ok=True)

# Colorblind-friendly palette
COLORS = {
    'success': '#009E73',      # Teal
    'failure': '#D55E00',      # Orange
    'goe_ref': '#0072B2',      # Blue
    'policy': '#CC79A7',       # Pink/purple
    'neutral': '#666666',      # Gray
    'entropy': '#F0E442',      # Yellow
    'bg_light': '#FAFAFA'      # Very light grey for background
}

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.titlesize': 14,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})


def draw_box(ax, x, y, width, height, label, sublabel=None, color='lightblue', 
             edgecolor='black', fontsize=10, sublabel_fontsize=8):
    """Draw a labeled box with consistent styling."""
    box = FancyBboxPatch((x - width/2, y - height/2), width, height,
                         boxstyle="round,pad=0.02,rounding_size=0.05",
                         facecolor=color, edgecolor=edgecolor, linewidth=1.5, zorder=2)
    ax.add_patch(box)
    
    # Main Label
    ax.text(x, y + (0.02 if sublabel else 0), label, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', wrap=True, zorder=3)
    
    # Sublabel
    if sublabel:
        ax.text(x, y - 0.05, sublabel, ha='center', va='top',
                fontsize=sublabel_fontsize, style='italic', wrap=True, zorder=3,
                linespacing=1.1)


def draw_arrow_connect(ax, x1, y1, x2, y2, color='black', style='->', linewidth=1.5, label=None, label_pos=0.5):
    """
    Draw an arrow between two points with optional labeling.
    """
    arrow = FancyArrowPatch((x1, y1), (x2, y2), 
                           arrowstyle=style, 
                           mutation_scale=15,
                           color=color, 
                           linewidth=linewidth, zorder=1)
    ax.add_patch(arrow)
    
    if label:
        # Calculate midpoint for label
        mx = x1 + (x2 - x1) * label_pos
        my = y1 + (y2 - y1) * label_pos
        # Add a small background box to label so it covers the arrow line if they overlap
        ax.text(mx, my + 0.02, label, ha='center', va='bottom', fontsize=8, 
                color=color, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=0.5))


def panel_a_framework(ax):
    """Panel A: SARL Framework Diagram - Spaced Layout"""
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis('off')
    ax.set_title('(a) SARL Framework: State Entropy Reinforcement Learning', pad=20, fontsize=12, fontweight='bold')
    
    # --- Layout Configuration ---
    # Rows (Vertical spacing increased)
    row_top = 0.82
    row_bot = 0.25
    
    # Columns (Horizontal spacing widened)
    col_left = 0.12
    col_mid = 0.5
    col_right = 0.88
    
    # Box Dimensions
    w_box = 0.22
    h_box = 0.18
    
    # --- Draw Boxes ---
    
    # 1. State (Top Left)
    draw_box(ax, col_left, row_top, w_box, h_box, 'State', 
             'Sparse SYK H(J)\nM active terms', 
             color='#FFFDE7', fontsize=10) # light yellow
             
    # 2. Policy (Top Mid)
    draw_box(ax, col_mid, row_top, w_box+0.02, h_box, 'Policy πθ(a|H)', 
             'Neural network\n(Action Selection)',
             color=COLORS['policy'], edgecolor='purple', fontsize=10)
             
    # 3. Action (Top Right)
    draw_box(ax, col_right, row_top, w_box, h_box, 'Action', 
             'Add/Remove/Modify\nInteraction Term',
             color='#EEEEEE', fontsize=10) # light gray
             
    # 4. Environment (Bottom Right)
    draw_box(ax, col_right, row_bot, w_box+0.02, h_box+0.02, 'Environment', 
             'Diagonalize H\n→ Parity-sector ⟨r⟩',
             color='#E0F7FA', fontsize=10) # light cyan
             
    # 5. Reward (Bottom Mid)
    draw_box(ax, col_mid, row_bot, w_box+0.04, h_box+0.02, 'Reward', 
             r'$R = R_{chaos}(\langle r \rangle) + \lambda \cdot H_{state}$',
             color='#E8F5E9', edgecolor=COLORS['success'], fontsize=10)
             
    # 6. Entropy (Bottom Left)
    draw_box(ax, col_left, row_bot, w_box, h_box, 'State Entropy', 
             'Diversity of\nvisited states',
             color=COLORS['entropy'], edgecolor='goldenrod', fontsize=10)

    # --- Draw Connections (Calculated based on box edges) ---
    
    # State -> Policy
    draw_arrow_connect(ax, col_left + w_box/2, row_top, col_mid - (w_box+0.02)/2, row_top, label='state')

    # Policy -> Action
    draw_arrow_connect(ax, col_mid + (w_box+0.02)/2, row_top, col_right - w_box/2, row_top, label='action')

    # Action -> Environment (Vertical Down)
    draw_arrow_connect(ax, col_right, row_top - h_box/2, col_right, row_bot + (h_box+0.02)/2, label='execute', label_pos=0.5)
    
    # Environment -> Reward
    draw_arrow_connect(ax, col_right - (w_box+0.02)/2, row_bot, col_mid + (w_box+0.04)/2, row_bot, 
                      color=COLORS['success'], label='⟨r⟩')

    # Entropy -> Reward
    draw_arrow_connect(ax, col_left + w_box/2, row_bot, col_mid - (w_box+0.04)/2, row_bot, 
                      color='goldenrod', label='H_state')

    # Reward -> Policy (The Update Loop - Vertical Up)
    draw_arrow_connect(ax, col_mid, row_bot + (h_box+0.02)/2, col_mid, row_top - h_box/2, 
                      color='purple', style='->', label='update θ')


    # --- Decorative Elements ---
    
    # Majorana graph in State box
    maj_x, maj_y = col_left - 0.07, row_top + 0.05
    for i, (dx, dy) in enumerate([(0, 0), (0.04, 0), (0.02, 0.03), (0.02, -0.03)]):
        c_color = COLORS['goe_ref'] if i < 2 else COLORS['failure']
        ax.add_patch(Circle((maj_x + dx, maj_y + dy), 0.012, facecolor=c_color, edgecolor='black', linewidth=0.5, zorder=5))
    # simple lines connecting dots
    ax.plot([maj_x, maj_x + 0.04], [maj_y, maj_y], 'k-', linewidth=0.8, zorder=4)
    ax.plot([maj_x, maj_x + 0.02], [maj_y, maj_y + 0.03], 'k-', linewidth=0.8, zorder=4)

    # Histogram icon in Environment box
    hist_x, hist_y = col_right - 0.06, row_bot - 0.05
    ax.bar([hist_x, hist_x + 0.02], [0.03, 0.025], width=0.015, 
           bottom=hist_y, color=[COLORS['goe_ref'], COLORS['success']], edgecolor='black', linewidth=0.3, zorder=5)


def panel_b_landscape(ax):
    """Panel B: Exploration vs Exploitation Landscape"""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 0.75) # Increased headroom for labels
    ax.set_title('(b) Schematic Search Landscape in Hamiltonian Space', pad=20, fontsize=12, fontweight='bold')
    ax.set_xlabel('Hamiltonian Space (schematic)', fontsize=11)
    ax.set_ylabel(r'Parity-Sector $\langle r \rangle$', fontsize=11)
    
    # Create rugged landscape
    x = np.linspace(0, 10, 500)
    
    # Peaks and Valleys
    landscape = (
        0.15 + 
        0.12 * np.exp(-((x - 2.5)**2) / 0.8) +    # Trap 1
        0.08 * np.exp(-((x - 4.0)**2) / 0.5) +    # Bump
        0.15 * np.exp(-((x - 5.5)**2) / 1.0) +    # Trap 2
        0.10 * np.exp(-((x - 7.0)**2) / 0.6) +    # Bump
        0.25 * np.exp(-((x - 8.8)**2) / 0.3)      # Global Opt
    )
    
    # Draw Landscape
    ax.fill_between(x, 0, landscape, alpha=0.2, color='gray')
    ax.plot(x, landscape, color='#444444', linewidth=1.5)
    
    # Threshold lines
    ax.axhline(y=0.53, color=COLORS['goe_ref'], linestyle=':', linewidth=1.5, alpha=0.8)
    ax.text(0.2, 0.54, 'GOE Reference', fontsize=9, color=COLORS['goe_ref'], fontweight='bold')
    
    # --- Annotations (Spaced out) ---
    
    # Trap Annotation
    ax.annotate('Integrable Trap\n(Local Optima)', xy=(2.5, 0.28), xytext=(2.5, 0.45),
                fontsize=9, ha='center', color=COLORS['failure'],
                arrowprops=dict(arrowstyle='->', color=COLORS['failure'], lw=1))
                
    # Goal Annotation
    ax.annotate('Sparse GOE\n(Target)', xy=(8.8, 0.42), xytext=(8.8, 0.60),
                fontsize=10, ha='center', color=COLORS['success'], fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=COLORS['success'], lw=1.5))

    # --- Trajectories ---

    # 1. Failure Case (Standard RL)
    t1_x = np.array([0.5, 1.2, 1.8, 2.3, 2.5, 2.6, 2.55, 2.5])
    t1_y = np.array([0.16, 0.18, 0.22, 0.26, 0.28, 0.27, 0.275, 0.28])
    ax.plot(t1_x, t1_y, color=COLORS['failure'], linewidth=2, linestyle='--', label='Standard RL (Trapped)')
    ax.scatter([0.5], [0.16], c=COLORS['failure'], s=50, marker='s', zorder=5) # Start
    ax.scatter([2.5], [0.28], c=COLORS['failure'], s=80, marker='X', zorder=5, edgecolors='white') # Die
    
    # 2. Success Case (SARL)
    t2_x = np.array([0.5, 1.5, 2.0, 3.0, 2.5, 4.5, 5.5, 6.5, 5.0, 7.0, 8.0, 8.5, 8.8])
    t2_y = np.array([0.16, 0.20, 0.24, 0.20, 0.18, 0.22, 0.30, 0.24, 0.20, 0.27, 0.32, 0.38, 0.42])
    
    ax.plot(t2_x, t2_y, color=COLORS['success'], linewidth=2, linestyle='-', label='SARL (Explores & Solves)')
    ax.scatter([8.8], [0.42], c=COLORS['success'], s=120, marker='*', zorder=10, edgecolors='white', linewidth=0.5) # Win

    # Escape Arrow (The "Hop")
    ax.annotate('Entropy kick\nescapes trap', xy=(3.5, 0.19), xytext=(3.5, 0.05),
                fontsize=8, color=COLORS['success'], ha='center',
                arrowprops=dict(arrowstyle='->', color=COLORS['success'], connectionstyle='arc3,rad=-0.2'))

    # Legend
    ax.legend(loc='upper left', bbox_to_anchor=(0, 0.95), fontsize=9, framealpha=0.95, edgecolor='#CCCCCC')


def generate_sarl_figure():
    """Generate the two-panel SARL mechanism figure."""
    print("Generating SARL Exploration Mechanism Figure...")
    
    # Increased Figure Size for spacing
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1, 1.1]})
    
    panel_a_framework(axes[0])
    panel_b_landscape(axes[1])
    
    plt.tight_layout(pad=3.0) # More padding between subplots
    
    # Save
    output_png = "figures/fig0_sarl_mechanism.png"
    output_pdf = "figures/fig0_sarl_mechanism.pdf"
    
    plt.savefig(output_png)
    plt.savefig(output_pdf)
    plt.close()
    
    print(f"  Saved: {output_png}")
    print(f"  Saved: {output_pdf}")


if __name__ == "__main__":
    generate_sarl_figure()
