"""
Sycamore 2D Grid Hardware Topology

Implements the actual Sycamore processor topology:
- 2D grid of qubits (configurable size, e.g., 5x5, 7x7, or full 53-qubit)
- Nearest-neighbor connectivity on the grid
- Qubit placement optimization
- SWAP cost estimation based on 2D Manhattan distance

Key insight: N Majorana fermions require N/2 logical qubits.
The question is: what's the minimum physical Sycamore region needed?
"""

import numpy as np
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass


@dataclass
class SycamoreGrid:
    """Represents a Sycamore processor grid."""
    rows: int
    cols: int
    use_snake_indexing: bool = False  # Google often uses snake/zig-zag indexing
    
    @property
    def n_qubits(self) -> int:
        """Total physical qubits available."""
        return self.rows * self.cols
    
    def qubit_to_coord(self, qubit_id: int) -> Tuple[int, int]:
        """Convert linear qubit ID to (row, col) coordinates.
        
        Supports both standard row-major and snake (zig-zag) indexing.
        """
        if self.use_snake_indexing:
            row = qubit_id // self.cols
            col = qubit_id % self.cols
            # Snake: odd rows are reversed
            if row % 2 == 1:
                col = self.cols - 1 - col
            return (row, col)
        else:
            return (qubit_id // self.cols, qubit_id % self.cols)
    
    def coord_to_qubit(self, row: int, col: int) -> int:
        """Convert (row, col) to linear qubit ID.
        
        Supports both standard row-major and snake (zig-zag) indexing.
        """
        if self.use_snake_indexing:
            # Snake: odd rows are reversed
            if row % 2 == 1:
                col = self.cols - 1 - col
            return row * self.cols + col
        else:
            return row * self.cols + col
    
    def get_neighbors(self, qubit_id: int) -> List[int]:
        """Get nearest neighbor qubits on the 2D grid."""
        row, col = self.qubit_to_coord(qubit_id)
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                neighbors.append(self.coord_to_qubit(nr, nc))
        return neighbors
    
    def manhattan_distance(self, q1: int, q2: int) -> int:
        """Manhattan distance between two qubits on the grid."""
        r1, c1 = self.qubit_to_coord(q1)
        r2, c2 = self.qubit_to_coord(q2)
        return abs(r1 - r2) + abs(c1 - c2)
    
    def are_adjacent(self, q1: int, q2: int) -> bool:
        """Check if two qubits are nearest neighbors."""
        return self.manhattan_distance(q1, q2) == 1
    
    def get_bounding_box(self, qubit_ids: List[int]) -> Tuple[int, int, int, int]:
        """Get bounding box (min_row, max_row, min_col, max_col) for a set of qubits."""
        if not qubit_ids:
            return (0, 0, 0, 0)
        coords = [self.qubit_to_coord(q) for q in qubit_ids]
        rows = [r for r, c in coords]
        cols = [c for r, c in coords]
        return (min(rows), max(rows), min(cols), max(cols))
    
    def get_subgrid(self, start_row: int, start_col: int, 
                    sub_rows: int, sub_cols: int) -> List[int]:
        """Get qubit IDs in a rectangular subgrid."""
        qubits = []
        for r in range(start_row, min(start_row + sub_rows, self.rows)):
            for c in range(start_col, min(start_col + sub_cols, self.cols)):
                qubits.append(self.coord_to_qubit(r, c))
        return qubits


# Standard Sycamore configurations
SYCAMORE_5x5 = SycamoreGrid(5, 5)   # 25 qubits (research subset)
SYCAMORE_7x7 = SycamoreGrid(7, 7)   # 49 qubits (approximate full size)
SYCAMORE_FULL = SycamoreGrid(6, 9)  # 54 qubits (actual Supremacy layout)


def estimate_swap_cost(logical_qubits: List[int], 
                       physical_placement: Dict[int, int],
                       grid: SycamoreGrid,
                       use_steiner: bool = True) -> int:
    """
    Estimate SWAP gates needed for a set of interacting logical qubits.
    
    Uses Steiner tree heuristic: cost ≈ bounding box semi-perimeter.
    This is more accurate than pairwise distances for 4-qubit interactions.
    
    Args:
        logical_qubits: List of logical qubit indices that need to interact
        physical_placement: Mapping from logical qubit ID to physical qubit ID
        grid: The Sycamore grid topology
        use_steiner: If True, use Steiner tree (bounding box) heuristic
        
    Returns:
        Estimated number of SWAP gates needed
    """
    if len(logical_qubits) < 2:
        return 0
    
    # Get physical qubit positions
    physical_qubits = [physical_placement[lq] for lq in logical_qubits 
                       if lq in physical_placement]
    
    if len(physical_qubits) < 2:
        return 0
    
    if use_steiner:
        # Steiner tree heuristic: cost ≈ semi-perimeter of bounding box
        # This approximates the minimum spanning tree on a 2D grid
        min_row, max_row, min_col, max_col = grid.get_bounding_box(physical_qubits)
        width = max_col - min_col
        height = max_row - min_row
        
        # Semi-perimeter: routes all qubits to a central meeting point
        # Factor of 0.8 accounts for parallelization (not all SWAPs sequential)
        steiner_cost = int((width + height) * 0.8)
        return max(0, steiner_cost)
    else:
        # Legacy pairwise heuristic (over-estimates for multi-qubit)
        total_swaps = 0
        for i in range(len(physical_qubits)):
            for j in range(i + 1, len(physical_qubits)):
                dist = grid.manhattan_distance(physical_qubits[i], physical_qubits[j])
                if dist > 1:
                    total_swaps += dist - 1
        return total_swaps


def find_compact_placement(n_logical_qubits: int, 
                           grid: SycamoreGrid) -> Tuple[Dict[int, int], int]:
    """
    Find a compact rectangular placement for logical qubits on the grid.
    
    Args:
        n_logical_qubits: Number of logical qubits to place
        grid: The Sycamore grid
        
    Returns:
        (placement_dict, physical_qubits_used)
    """
    # Find smallest rectangle that fits n_logical_qubits
    best_area = float('inf')
    best_dims = (1, n_logical_qubits)
    
    for rows in range(1, grid.rows + 1):
        cols = (n_logical_qubits + rows - 1) // rows
        if cols <= grid.cols:
            area = rows * cols
            if area < best_area:
                best_area = area
                best_dims = (rows, cols)
    
    # Place in top-left corner of grid
    placement = {}
    logical_idx = 0
    for r in range(best_dims[0]):
        for c in range(best_dims[1]):
            if logical_idx >= n_logical_qubits:
                break
            physical_id = grid.coord_to_qubit(r, c)
            placement[logical_idx] = physical_id
            logical_idx += 1
    
    return placement, best_dims[0] * best_dims[1]


def estimate_hardware_cost_2d(selected_terms: List[Tuple[int, int, int, int]],
                               n_majoranas: int,
                               grid: SycamoreGrid = SYCAMORE_5x5,
                               gate_fidelity: float = 0.995) -> Dict:
    """
    Estimate hardware cost using proper 2D Sycamore topology.
    
    Args:
        selected_terms: List of (i, j, k, l) Majorana index tuples
        n_majoranas: Total number of Majorana fermions
        grid: Sycamore grid to use
        gate_fidelity: Single 2-qubit gate fidelity
        
    Returns:
        Dictionary with hardware metrics
    """
    n_logical_qubits = n_majoranas // 2
    
    if n_logical_qubits > grid.n_qubits:
        return {
            'feasible': False,
            'error': f'Need {n_logical_qubits} qubits but grid only has {grid.n_qubits}',
            'physical_qubits_needed': n_logical_qubits,
            'physical_qubits_available': grid.n_qubits
        }
    
    if len(selected_terms) == 0:
        return {
            'feasible': True,
            'swaps': 0,
            'depth': 0,
            'fidelity': 1.0,
            'n_terms': 0,
            'physical_qubits_used': 0
        }
    
    # Find which logical qubits are actually used
    used_logical_qubits = set()
    for (i, j, k, l) in selected_terms:
        used_logical_qubits.update([i // 2, j // 2, k // 2, l // 2])
    
    n_used = len(used_logical_qubits)
    
    # Get compact placement
    placement, physical_used = find_compact_placement(n_used, grid)
    
    # Remap to only used qubits
    used_list = sorted(used_logical_qubits)
    logical_to_compact = {lq: idx for idx, lq in enumerate(used_list)}
    
    # Estimate SWAP cost for each term
    total_swaps = 0
    for (i, j, k, l) in selected_terms:
        logical_qubits = sorted(set([i // 2, j // 2, k // 2, l // 2]))
        compact_qubits = [logical_to_compact[lq] for lq in logical_qubits]
        term_swaps = estimate_swap_cost(compact_qubits, placement, grid)
        total_swaps += term_swaps
    
    # Circuit depth estimate
    # Each SWAP = 3 CZ gates, each term layer = 1
    estimated_depth = total_swaps * 3 + len(selected_terms)
    
    # Fidelity estimate
    total_2q_gates = total_swaps * 3 + len(selected_terms) * 2  # Each term needs ~2 CZ gates
    estimated_fidelity = gate_fidelity ** total_2q_gates
    
    return {
        'feasible': True,
        'swaps': total_swaps,
        'depth': estimated_depth,
        'fidelity': estimated_fidelity,
        'n_terms': len(selected_terms),
        'logical_qubits_used': n_used,
        'physical_qubits_used': physical_used,
        'grid_size': (grid.rows, grid.cols),
        'placement': placement
    }


def find_minimum_grid_size(selected_terms: List[Tuple[int, int, int, int]],
                            n_majoranas: int,
                            target_fidelity: float = 0.90,
                            gate_fidelity: float = 0.995) -> Dict:
    """
    Find the minimum Sycamore grid size needed to implement the Hamiltonian
    with acceptable fidelity.
    
    Args:
        selected_terms: Sparse SYK terms
        n_majoranas: System size
        target_fidelity: Minimum acceptable fidelity
        gate_fidelity: Per-gate fidelity
        
    Returns:
        Dictionary with minimum grid info
    """
    n_logical = n_majoranas // 2
    
    # Try increasingly larger grids
    for size in range(2, 10):
        for rows in range(2, size + 1):
            cols = size - rows + 2
            if rows * cols >= n_logical:
                grid = SycamoreGrid(rows, cols)
                result = estimate_hardware_cost_2d(
                    selected_terms, n_majoranas, grid, gate_fidelity
                )
                if result.get('feasible', False) and result.get('fidelity', 0) >= target_fidelity:
                    return {
                        'minimum_grid': (rows, cols),
                        'minimum_physical_qubits': rows * cols,
                        'fidelity': result['fidelity'],
                        'swaps': result['swaps'],
                        'depth': result['depth']
                    }
    
    return {
        'error': 'Could not find feasible grid',
        'minimum_physical_qubits': None
    }


# Legacy compatibility - redirect old function to new
def estimate_hardware_cost(selected_terms: List[Tuple[int, int, int, int]], 
                           n_qubits: int,
                           gate_fidelity: float = 0.995) -> Dict[str, float]:
    """
    Legacy wrapper for backward compatibility.
    Now uses 2D topology internally.
    """
    result = estimate_hardware_cost_2d(
        selected_terms, 
        n_qubits * 2,  # Convert qubits back to Majoranas
        SYCAMORE_5x5, 
        gate_fidelity
    )
    
    # Return legacy format
    return {
        'swaps': result.get('swaps', 0),
        'depth': result.get('depth', 0),
        'fidelity': result.get('fidelity', 1.0),
        'n_terms': result.get('n_terms', 0)
    }


def generate_sycamore_compatible_terms(n_majoranas: int,
                                        grid: SycamoreGrid,
                                        max_distance: int = 2) -> List[Tuple[int, int, int, int]]:
    """
    Generate 4-body terms that are efficiently implementable on Sycamore.
    
    Terms are limited to involve qubits within max_distance on the 2D grid.
    
    Args:
        n_majoranas: Number of Majorana fermions
        grid: Sycamore grid
        max_distance: Maximum Manhattan distance between qubits in a term
        
    Returns:
        List of (i, j, k, l) Majorana indices for valid terms
    """
    from itertools import combinations
    
    n_qubits = n_majoranas // 2
    
    # Get placement for logical qubits
    placement, _ = find_compact_placement(n_qubits, grid)
    
    valid_terms = []
    
    # Generate all possible 4-Majorana combinations
    for combo in combinations(range(n_majoranas), 4):
        i, j, k, l = combo
        qubits = sorted(set([i // 2, j // 2, k // 2, l // 2]))
        
        if len(qubits) < 2:
            continue  # All on same qubit, not interesting
            
        # Check if all qubits are within max_distance of each other
        max_dist = 0
        for q1 in qubits:
            for q2 in qubits:
                if q1 in placement and q2 in placement:
                    dist = grid.manhattan_distance(placement[q1], placement[q2])
                    max_dist = max(max_dist, dist)
        
        if max_dist <= max_distance:
            valid_terms.append((i, j, k, l))
    
    return valid_terms


# Keep old function name for compatibility
SYCAMORE_CONNECTIVITY_RANGE = 4  # Legacy constant

def generate_sycamore_term_space(n_majoranas: int, 
                                  connectivity_range: int = SYCAMORE_CONNECTIVITY_RANGE
                                  ) -> List[Tuple[int, int, int, int]]:
    """
    Legacy function - now uses 2D grid topology.
    """
    return generate_sycamore_compatible_terms(n_majoranas, SYCAMORE_5x5, max_distance=2)


def compute_qubit_connectivity(selected_terms: List[Tuple[int, int, int, int]],
                               n_qubits: int) -> float:
    """Legacy function - compute connectivity ratio."""
    if len(selected_terms) == 0:
        return 0.0
        
    edges = set()
    for (i, j, k, l) in selected_terms:
        qubits = sorted(set([i // 2, j // 2, k // 2, l // 2]))
        for idx in range(len(qubits) - 1):
            edges.add((qubits[idx], qubits[idx + 1]))
    
    max_edges = n_qubits * (n_qubits - 1) / 2
    return len(edges) / max_edges if max_edges > 0 else 0


def get_qubit_coverage(selected_terms: List[Tuple[int, int, int, int]],
                       n_qubits: int) -> float:
    """Legacy function - compute coverage ratio."""
    if len(selected_terms) == 0:
        return 0.0
        
    qubits_used = set()
    for (i, j, k, l) in selected_terms:
        qubits_used.update([i // 2, j // 2, k // 2, l // 2])
    
    return len(qubits_used) / n_qubits
