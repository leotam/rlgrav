#!/usr/bin/env python
"""
Topological Comparison for GOE Winners

Compares discovered chaotic Hamiltonians to identify "Fast Scrambler" properties:
1. Graph Diameter: Smaller = faster scrambling (key for traversable wormholes)
2. Spectral Gap: Larger = better mixing (related to Lyapunov exponent)
3. Algebraic Connectivity: Fiedler value (expansion properties)
4. Degree Distribution: Hub-spoke vs. regular

Reference: Fast scramblers saturate the bound λ_L ≤ 2πT/ℏ
Maldacena-Shenker-Stanford: SYK is a maximal scrambler
"""

import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple, Dict
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    print("Error: networkx required for this script")
    sys.exit(1)


def build_majorana_graph(terms: List[Tuple[int, int, int, int]]) -> nx.Graph:
    """Build graph where edges connect co-occurring Majoranas in SYK terms."""
    G = nx.Graph()
    for term in terms:
        for i in range(len(term)):
            for j in range(i+1, len(term)):
                if G.has_edge(term[i], term[j]):
                    G[term[i]][term[j]]['weight'] += 1
                else:
                    G.add_edge(term[i], term[j], weight=1)
    return G


def compute_scrambler_metrics(G: nx.Graph, name: str) -> Dict:
    """
    Compute metrics relevant to fast scrambling:
    
    - Diameter: Maximum shortest path (smaller = faster mixing)
    - Spectral Gap: λ₁ - λ₂ of adjacency (larger = better expansion)
    - Algebraic Connectivity: Second smallest Laplacian eigenvalue
    - Average Path Length: Mean shortest path (smaller = faster scrambling)
    """
    results = {'name': name}
    
    # Basic properties
    results['n_nodes'] = G.number_of_nodes()
    results['n_edges'] = G.number_of_edges()
    results['avg_degree'] = 2 * G.number_of_edges() / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
    
    # Connectivity check
    results['is_connected'] = nx.is_connected(G)
    
    if not results['is_connected']:
        # Use largest connected component
        largest_cc = max(nx.connected_components(G), key=len)
        G_connected = G.subgraph(largest_cc).copy()
        results['connected_fraction'] = len(largest_cc) / G.number_of_nodes()
    else:
        G_connected = G
        results['connected_fraction'] = 1.0
    
    # Diameter (KEY METRIC for fast scrambling)
    if G_connected.number_of_nodes() > 1:
        results['diameter'] = nx.diameter(G_connected)
        results['radius'] = nx.radius(G_connected)
        results['avg_path_length'] = nx.average_shortest_path_length(G_connected)
    
    # Clustering
    results['avg_clustering'] = nx.average_clustering(G)
    
    # Spectral properties
    if G.number_of_nodes() > 2:
        try:
            # Adjacency matrix eigenvalues
            adj_matrix = nx.to_numpy_array(G)
            adj_eigs = np.linalg.eigvalsh(adj_matrix)
            adj_eigs = np.sort(adj_eigs)[::-1]  # Descending
            
            results['spectral_gap'] = adj_eigs[0] - adj_eigs[1]
            results['max_eigenvalue'] = adj_eigs[0]
            results['second_eigenvalue'] = adj_eigs[1]
            
            # Laplacian eigenvalues (for algebraic connectivity)
            laplacian = nx.laplacian_matrix(G).toarray()
            lap_eigs = np.sort(np.linalg.eigvalsh(laplacian))
            
            results['algebraic_connectivity'] = lap_eigs[1] if len(lap_eigs) > 1 else 0
        except Exception as e:
            results['spectral_error'] = str(e)
    
    # Degree distribution
    degrees = [d for _, d in G.degree()]
    results['min_degree'] = min(degrees)
    results['max_degree'] = max(degrees)
    results['degree_std'] = np.std(degrees)
    
    return results


def compare_hamiltonians(pkl_paths: List[str], 
                         names: List[str],
                         output_dir: str = "topology_comparison") -> Dict:
    """
    Compare multiple discovered Hamiltonians for scrambling properties.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("TOPOLOGICAL COMPARISON: FAST SCRAMBLER ANALYSIS")
    print("=" * 80)
    print("\nKey metrics for traversable wormholes:")
    print("  • Small Diameter → Fast information spreading")
    print("  • Large Spectral Gap → Strong mixing")
    print("  • High Algebraic Connectivity → Expander-like")
    print()
    
    all_results = []
    graphs = []
    
    for pkl_path, name in zip(pkl_paths, names):
        print(f"\n{'='*40}")
        print(f"Analyzing: {name}")
        print(f"{'='*40}")
        
        # Load Hamiltonian
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        
        terms = data['terms']
        n_maj = data.get('n_majoranas', 24)
        
        print(f"  Terms: {len(terms)}, N_Majoranas: {n_maj}")
        
        # Build graph
        G = build_majorana_graph(terms)
        graphs.append(G)
        
        # Compute metrics
        results = compute_scrambler_metrics(G, name)
        results['n_terms'] = len(terms)
        results['n_majoranas'] = n_maj
        results['pkl_path'] = pkl_path
        
        all_results.append(results)
        
        print(f"\n  Graph Properties:")
        print(f"    Nodes: {results['n_nodes']}")
        print(f"    Edges: {results['n_edges']}")
        print(f"    Avg Degree: {results['avg_degree']:.2f}")
        
        print(f"\n  Fast Scrambler Metrics:")
        print(f"    Diameter: {results.get('diameter', 'N/A')} (smaller = faster)")
        print(f"    Avg Path Length: {results.get('avg_path_length', 'N/A'):.3f}" if 'avg_path_length' in results else "    Avg Path Length: N/A")
        print(f"    Spectral Gap: {results.get('spectral_gap', 'N/A'):.3f}" if 'spectral_gap' in results else "    Spectral Gap: N/A")
        print(f"    Algebraic Connectivity: {results.get('algebraic_connectivity', 'N/A'):.3f}" if 'algebraic_connectivity' in results else "    Algebraic Connectivity: N/A")
    
    # Side-by-side comparison
    print("\n" + "=" * 80)
    print("SIDE-BY-SIDE COMPARISON")
    print("=" * 80)
    
    # Create comparison table
    metrics = ['n_terms', 'n_nodes', 'diameter', 'avg_path_length', 
               'spectral_gap', 'algebraic_connectivity', 'avg_clustering']
    
    print(f"\n{'Metric':<25}", end="")
    for r in all_results:
        print(f"{r['name']:<20}", end="")
    print()
    print("-" * (25 + 20 * len(all_results)))
    
    for metric in metrics:
        print(f"{metric:<25}", end="")
        for r in all_results:
            val = r.get(metric, 'N/A')
            if isinstance(val, float):
                print(f"{val:<20.4f}", end="")
            else:
                print(f"{str(val):<20}", end="")
        print()
    
    # Determine winner for each metric
    print("\n" + "=" * 80)
    print("FAST SCRAMBLER VERDICT")
    print("=" * 80)
    
    # Smaller diameter is better
    diameters = [r.get('diameter', float('inf')) for r in all_results]
    best_diameter_idx = np.argmin(diameters)
    
    # Larger spectral gap is better
    spectral_gaps = [r.get('spectral_gap', 0) for r in all_results]
    best_spectral_idx = np.argmax(spectral_gaps)
    
    # Smaller avg path length is better
    path_lengths = [r.get('avg_path_length', float('inf')) for r in all_results]
    best_path_idx = np.argmin(path_lengths)
    
    print(f"\n  Best Diameter: {all_results[best_diameter_idx]['name']} ({diameters[best_diameter_idx]})")
    print(f"  Best Spectral Gap: {all_results[best_spectral_idx]['name']} ({spectral_gaps[best_spectral_idx]:.3f})")
    print(f"  Best Avg Path: {all_results[best_path_idx]['name']} ({path_lengths[best_path_idx]:.3f})")
    
    # Overall fast scrambler score (lower diameter + higher spectral gap)
    scrambler_scores = []
    for i, r in enumerate(all_results):
        diameter = r.get('diameter', 10)
        spectral = r.get('spectral_gap', 0)
        # Normalize: lower diameter is better, higher spectral is better
        score = spectral / diameter if diameter > 0 else 0
        scrambler_scores.append(score)
        r['scrambler_score'] = score
    
    best_scrambler_idx = np.argmax(scrambler_scores)
    
    print(f"\n  ★ BEST FAST SCRAMBLER: {all_results[best_scrambler_idx]['name']}")
    print(f"    (Score = Spectral Gap / Diameter = {scrambler_scores[best_scrambler_idx]:.3f})")
    
    if len(all_results) >= 2:
        if best_scrambler_idx == 1:  # M=18 is better
            print("\n  → SARL is building MORE EFFICIENT scramblers than early discovery!")
            print("    This supports systematic discovery of traversable wormhole candidates.")
        else:
            print("\n  → Original M=12 remains the best fast scrambler.")
            print("    SARL may be finding chaos but not optimizing for scrambling.")
    
    # Visualization
    fig, axes = plt.subplots(1, len(graphs), figsize=(6 * len(graphs), 5))
    if len(graphs) == 1:
        axes = [axes]
    
    for ax, G, r in zip(axes, graphs, all_results):
        pos = nx.spring_layout(G, seed=42)
        degrees = dict(G.degree())
        node_colors = [degrees[n] for n in G.nodes()]
        
        nx.draw(G, pos, ax=ax,
               node_color=node_colors, cmap=plt.cm.Reds,
               node_size=300, with_labels=True, font_size=7)
        
        title = f"{r['name']}\n"
        title += f"D={r.get('diameter', '?')}, "
        title += f"Gap={r.get('spectral_gap', 0):.2f}"
        ax.set_title(title)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'scrambler_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Visualization saved to: {plot_path}")
    
    # Save results
    results_path = os.path.join(output_dir, 'scrambler_comparison.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump({
            'hamiltonians': all_results,
            'best_scrambler': all_results[best_scrambler_idx]['name']
        }, f)
    print(f"  Results saved to: {results_path}")
    
    return {'hamiltonians': all_results, 'best_scrambler_idx': best_scrambler_idx}


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Topological Comparison for Fast Scramblers")
    parser.add_argument("pkl_files", nargs='+', help="Paths to Hamiltonian pickles")
    parser.add_argument("--names", nargs='+', help="Names for each Hamiltonian")
    parser.add_argument("--output", type=str, default="topology_comparison",
                        help="Output directory")
    args = parser.parse_args()
    
    names = args.names if args.names else [f"H{i+1}" for i in range(len(args.pkl_files))]
    
    compare_hamiltonians(args.pkl_files, names, args.output)
