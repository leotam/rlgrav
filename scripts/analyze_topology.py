#!/usr/bin/env python
"""
Topology Analyzer for Discovered SYK Hamiltonians

Analyzes structural patterns in term selection:
1. Hub-Spoke Analysis: Are some Majoranas highly connected?
2. Expander Graph Properties: Is connectivity balanced?
3. Core-Periphery Detection: Dense core + sparse bridges?
4. Sycamore Grid Mapping: How does topology map to hardware?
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
    print("Warning: networkx not available, some analysis limited")


def analyze_degree_distribution(terms: List[Tuple[int, int, int, int]], 
                                n_majoranas: int) -> Dict:
    """
    Analyze Majorana degree distribution (hub-spoke pattern).
    """
    maj_counts = Counter()
    for term in terms:
        maj_counts.update(term)
    
    degrees = [maj_counts.get(i, 0) for i in range(n_majoranas)]
    
    # Identify hubs (high degree) and spokes (low degree)
    mean_degree = np.mean(degrees)
    std_degree = np.std(degrees)
    
    hubs = [i for i in range(n_majoranas) if maj_counts.get(i, 0) > mean_degree + std_degree]
    spokes = [i for i in range(n_majoranas) if maj_counts.get(i, 0) > 0 and maj_counts.get(i, 0) < mean_degree - std_degree]
    cold = [i for i in range(n_majoranas) if maj_counts.get(i, 0) == 0]
    
    return {
        'degree_distribution': dict(maj_counts),
        'mean_degree': float(mean_degree),
        'std_degree': float(std_degree),
        'hubs': hubs,
        'spokes': spokes,
        'cold_majoranas': cold,
        'is_hub_spoke': len(hubs) > 0 and std_degree > mean_degree * 0.5
    }


def analyze_term_structure(terms: List[Tuple[int, int, int, int]]) -> Dict:
    """
    Analyze how terms are structured (low-index core, bridges, periphery).
    """
    n_terms = len(terms)
    
    # Categorize by index ranges
    all_maj = set()
    for t in terms:
        all_maj.update(t)
    
    median_maj = np.median(list(all_maj))
    
    low_idx_terms = [t for t in terms if all(m < median_maj for m in t)]
    high_idx_terms = [t for t in terms if all(m >= median_maj for m in t)]
    bridge_terms = [t for t in terms if any(m < median_maj for m in t) and any(m >= median_maj for m in t)]
    
    return {
        'n_terms': n_terms,
        'low_index_terms': len(low_idx_terms),
        'high_index_terms': len(high_idx_terms),
        'bridge_terms': len(bridge_terms),
        'bridge_fraction': len(bridge_terms) / n_terms if n_terms > 0 else 0,
        'is_core_periphery': len(low_idx_terms) > 0 and len(bridge_terms) > 0
    }


def build_majorana_graph(terms: List[Tuple[int, int, int, int]]) -> 'nx.Graph':
    """
    Build graph where nodes are Majoranas, edges connect co-occurring Majoranas.
    """
    if not HAS_NETWORKX:
        return None
    
    G = nx.Graph()
    
    for term in terms:
        for i in range(len(term)):
            for j in range(i+1, len(term)):
                if G.has_edge(term[i], term[j]):
                    G[term[i]][term[j]]['weight'] += 1
                else:
                    G.add_edge(term[i], term[j], weight=1)
    
    return G


def analyze_graph_properties(G: 'nx.Graph') -> Dict:
    """
    Compute graph-theoretic properties relevant to chaos.
    """
    if G is None:
        return {'error': 'networkx not available'}
    
    results = {
        'n_nodes': G.number_of_nodes(),
        'n_edges': G.number_of_edges()
    }
    
    if G.number_of_nodes() > 0:
        # Clustering coefficient (low = more expander-like)
        results['avg_clustering'] = nx.average_clustering(G)
        
        # Check if connected
        results['is_connected'] = nx.is_connected(G)
        
        if results['is_connected']:
            # Diameter (small = good for mixing)
            results['diameter'] = nx.diameter(G)
            results['avg_path_length'] = nx.average_shortest_path_length(G)
        
        # Clique analysis
        cliques = list(nx.find_cliques(G))
        results['max_clique_size'] = max(len(c) for c in cliques) if cliques else 0
        results['n_cliques'] = len(cliques)
        
        # Algebraic connectivity (Fiedler value) - related to mixing
        if results['is_connected']:
            try:
                results['algebraic_connectivity'] = nx.algebraic_connectivity(G)
            except:
                pass
    
    return results


def analyze_expander_properties(G: 'nx.Graph') -> Dict:
    """
    Check if graph has expander-like properties (good for chaos).
    
    Expanders have:
    - High connectivity
    - Small diameter
    - Good spectral gap
    """
    if G is None or G.number_of_nodes() == 0:
        return {'is_expander': False}
    
    results = {}
    
    # Degree regularity
    degrees = [d for _, d in G.degree()]
    results['min_degree'] = min(degrees)
    results['max_degree'] = max(degrees)
    results['degree_variance'] = np.var(degrees)
    
    # Spectral analysis (eigenvalues of adjacency)
    try:
        adj_matrix = nx.to_numpy_array(G)
        eigenvalues = np.linalg.eigvalsh(adj_matrix)
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending
        
        # Spectral gap (difference between largest and second-largest eigenvalue)
        if len(eigenvalues) >= 2:
            results['spectral_gap'] = eigenvalues[0] - eigenvalues[1]
            results['second_eigenvalue'] = eigenvalues[1]
    except:
        pass
    
    # Expander heuristic: high spectral gap + low diameter + regular degree
    is_expander = (
        results.get('spectral_gap', 0) > 1.0 and
        results.get('degree_variance', float('inf')) < 4.0
    )
    results['is_expander_like'] = is_expander
    
    return results


def run_topology_analysis(pkl_path: str, output_dir: str = "topology_analysis") -> Dict:
    """
    Run complete topology analysis on a discovered Hamiltonian.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("TOPOLOGY ANALYSIS")
    print("=" * 70)
    print(f"Source: {pkl_path}")
    
    # Load data
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    terms = data['terms']
    n_majoranas = data.get('n_majoranas', 24)
    
    print(f"N_Majoranas: {n_majoranas}, Terms: {len(terms)}")
    
    results = {
        'pkl_path': pkl_path,
        'n_majoranas': n_majoranas,
        'n_terms': len(terms),
        'terms': terms
    }
    
    # 1. Degree distribution
    print("\n[1/4] Analyzing Degree Distribution...")
    degree_result = analyze_degree_distribution(terms, n_majoranas)
    results['degree'] = degree_result
    
    print(f"  Mean degree: {degree_result['mean_degree']:.2f} ± {degree_result['std_degree']:.2f}")
    print(f"  Hubs: {degree_result['hubs']}")
    print(f"  Cold Majoranas: {degree_result['cold_majoranas']}")
    if degree_result['is_hub_spoke']:
        print("  → HUB-SPOKE structure detected")
    
    # 2. Term structure
    print("\n[2/4] Analyzing Term Structure...")
    struct_result = analyze_term_structure(terms)
    results['structure'] = struct_result
    
    print(f"  Low-index core: {struct_result['low_index_terms']} terms")
    print(f"  Bridge terms: {struct_result['bridge_terms']} terms")
    print(f"  Periphery: {struct_result['high_index_terms']} terms")
    if struct_result['is_core_periphery']:
        print("  → CORE-PERIPHERY structure detected")
    
    # 3. Graph properties
    print("\n[3/4] Building Graph and Computing Properties...")
    G = build_majorana_graph(terms)
    graph_result = analyze_graph_properties(G)
    results['graph'] = graph_result
    
    if 'error' not in graph_result:
        print(f"  Nodes: {graph_result['n_nodes']}, Edges: {graph_result['n_edges']}")
        print(f"  Clustering coefficient: {graph_result.get('avg_clustering', 'N/A'):.3f}")
        print(f"  Connected: {graph_result.get('is_connected', False)}")
        if graph_result.get('is_connected'):
            print(f"  Diameter: {graph_result.get('diameter', 'N/A')}")
        print(f"  Max clique size: {graph_result.get('max_clique_size', 'N/A')}")
    
    # 4. Expander properties
    print("\n[4/4] Checking Expander Properties...")
    expander_result = analyze_expander_properties(G)
    results['expander'] = expander_result
    
    if 'spectral_gap' in expander_result:
        print(f"  Spectral gap: {expander_result['spectral_gap']:.3f}")
    print(f"  Degree variance: {expander_result.get('degree_variance', 'N/A'):.3f}")
    
    if expander_result.get('is_expander_like'):
        print("  → EXPANDER-LIKE structure (good for chaos)")
    
    # Summary
    print("\n" + "=" * 70)
    print("TOPOLOGY SUMMARY")
    print("=" * 70)
    
    patterns = []
    if degree_result['is_hub_spoke']:
        patterns.append("Hub-Spoke")
    if struct_result['is_core_periphery']:
        patterns.append("Core-Periphery")
    if expander_result.get('is_expander_like'):
        patterns.append("Expander-Like")
    
    if patterns:
        print(f"\nDetected patterns: {', '.join(patterns)}")
    else:
        print("\nNo strong structural patterns detected")
    
    results['patterns'] = patterns
    
    # Visualize if possible
    if HAS_NETWORKX and G is not None:
        try:
            fig, ax = plt.subplots(figsize=(10, 10))
            pos = nx.spring_layout(G, seed=42)
            
            # Color by degree
            degrees = dict(G.degree())
            node_colors = [degrees[n] for n in G.nodes()]
            
            nx.draw(G, pos, ax=ax, 
                   node_color=node_colors, cmap=plt.cm.Reds,
                   node_size=500, with_labels=True, font_size=8)
            
            ax.set_title(f"Majorana Connectivity Graph\n({len(terms)} terms, {len(G.nodes())} active Majoranas)")
            
            plot_path = os.path.join(output_dir, 'topology_graph.png')
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"\nVisualization saved to: {plot_path}")
        except Exception as e:
            print(f"\nCould not generate visualization: {e}")
    
    # Save results
    results_path = os.path.join(output_dir, 'topology_analysis.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to: {results_path}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Topology Analysis")
    parser.add_argument("pkl", type=str, help="Path to Hamiltonian pickle")
    parser.add_argument("--output", type=str, default="topology_analysis",
                        help="Output directory")
    args = parser.parse_args()
    
    run_topology_analysis(args.pkl, args.output)
