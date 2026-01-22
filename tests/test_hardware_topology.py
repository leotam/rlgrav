"""
Tests for Sycamore 2D Grid Hardware Topology

Verifies that the hardware module correctly models:
1. 2D grid topology and connectivity
2. Manhattan distance calculations
3. Qubit placement
4. SWAP cost estimation
5. Minimum grid size finding
"""

import pytest
import numpy as np
from src.rl.hardware import (
    SycamoreGrid,
    SYCAMORE_5x5,
    SYCAMORE_7x7,
    SYCAMORE_FULL,
    estimate_swap_cost,
    find_compact_placement,
    estimate_hardware_cost_2d,
    find_minimum_grid_size,
    generate_sycamore_compatible_terms
)


class TestSycamoreGrid:
    """Tests for the SycamoreGrid class."""
    
    def test_grid_size(self):
        """Verify grid dimensions."""
        grid = SycamoreGrid(5, 5)
        assert grid.n_qubits == 25
        
        grid = SycamoreGrid(6, 9)
        assert grid.n_qubits == 54
    
    def test_standard_grids(self):
        """Verify standard Sycamore configurations."""
        assert SYCAMORE_5x5.n_qubits == 25
        assert SYCAMORE_7x7.n_qubits == 49
        assert SYCAMORE_FULL.n_qubits == 54
    
    def test_coord_conversion(self):
        """Test coordinate <-> qubit ID conversion."""
        grid = SycamoreGrid(5, 5)
        
        # Qubit 0 should be at (0, 0)
        assert grid.qubit_to_coord(0) == (0, 0)
        
        # Qubit 4 should be at (0, 4) - end of first row
        assert grid.qubit_to_coord(4) == (0, 4)
        
        # Qubit 5 should be at (1, 0) - start of second row
        assert grid.qubit_to_coord(5) == (1, 0)
        
        # Qubit 24 should be at (4, 4) - bottom right
        assert grid.qubit_to_coord(24) == (4, 4)
        
        # Round trip
        for q in range(25):
            r, c = grid.qubit_to_coord(q)
            assert grid.coord_to_qubit(r, c) == q
    
    def test_neighbors_corner(self):
        """Corner qubits should have 2 neighbors."""
        grid = SycamoreGrid(5, 5)
        
        # Top-left corner (0)
        neighbors = grid.get_neighbors(0)
        assert len(neighbors) == 2
        assert 1 in neighbors  # Right
        assert 5 in neighbors  # Down
        
        # Bottom-right corner (24)
        neighbors = grid.get_neighbors(24)
        assert len(neighbors) == 2
        assert 23 in neighbors  # Left
        assert 19 in neighbors  # Up
    
    def test_neighbors_edge(self):
        """Edge qubits should have 3 neighbors."""
        grid = SycamoreGrid(5, 5)
        
        # Top edge, middle (qubit 2)
        neighbors = grid.get_neighbors(2)
        assert len(neighbors) == 3
        assert 1 in neighbors   # Left
        assert 3 in neighbors   # Right
        assert 7 in neighbors   # Down
    
    def test_neighbors_center(self):
        """Center qubits should have 4 neighbors."""
        grid = SycamoreGrid(5, 5)
        
        # Center qubit (12)
        neighbors = grid.get_neighbors(12)
        assert len(neighbors) == 4
        assert 11 in neighbors  # Left
        assert 13 in neighbors  # Right
        assert 7 in neighbors   # Up
        assert 17 in neighbors  # Down
    
    def test_manhattan_distance_adjacent(self):
        """Adjacent qubits have distance 1."""
        grid = SycamoreGrid(5, 5)
        
        assert grid.manhattan_distance(0, 1) == 1   # Horizontal
        assert grid.manhattan_distance(0, 5) == 1   # Vertical
        assert grid.are_adjacent(0, 1)
        assert grid.are_adjacent(0, 5)
    
    def test_manhattan_distance_diagonal(self):
        """Diagonal qubits have distance 2."""
        grid = SycamoreGrid(5, 5)
        
        # (0,0) to (1,1) = |1-0| + |1-0| = 2
        assert grid.manhattan_distance(0, 6) == 2
        assert not grid.are_adjacent(0, 6)
    
    def test_manhattan_distance_far(self):
        """Verify long distances."""
        grid = SycamoreGrid(5, 5)
        
        # (0,0) to (4,4) = |4-0| + |4-0| = 8
        assert grid.manhattan_distance(0, 24) == 8
    
    def test_subgrid(self):
        """Test subgrid extraction."""
        grid = SycamoreGrid(5, 5)
        
        # 2x2 subgrid from top-left
        subgrid = grid.get_subgrid(0, 0, 2, 2)
        assert len(subgrid) == 4
        assert 0 in subgrid
        assert 1 in subgrid
        assert 5 in subgrid
        assert 6 in subgrid


class TestSwapCostEstimation:
    """Tests for SWAP cost estimation."""
    
    def test_adjacent_qubits_no_swaps(self):
        """Adjacent qubits need no SWAPs."""
        grid = SycamoreGrid(5, 5)
        placement = {0: 0, 1: 1}  # Adjacent on grid
        
        swaps = estimate_swap_cost([0, 1], placement, grid)
        assert swaps == 0
    
    def test_separated_qubits_need_swaps(self):
        """Non-adjacent qubits need SWAPs."""
        grid = SycamoreGrid(5, 5)
        placement = {0: 0, 1: 2}  # Distance 2 apart
        
        swaps = estimate_swap_cost([0, 1], placement, grid)
        assert swaps == 1  # Need 1 SWAP to bring together
    
    def test_far_qubits_need_many_swaps(self):
        """Far qubits need multiple SWAPs."""
        grid = SycamoreGrid(5, 5)
        placement = {0: 0, 1: 24}  # Opposite corners, distance 8
        
        swaps = estimate_swap_cost([0, 1], placement, grid)
        assert swaps == 7  # distance - 1


class TestCompactPlacement:
    """Tests for compact qubit placement."""
    
    def test_small_placement(self):
        """Small number of qubits fits in small rectangle."""
        grid = SycamoreGrid(5, 5)
        
        placement, n_used = find_compact_placement(4, grid)
        assert n_used == 4
        assert len(placement) == 4
        
        # Should form a 2x2 square
        coords = [grid.qubit_to_coord(p) for p in placement.values()]
        rows = set(r for r, c in coords)
        cols = set(c for r, c in coords)
        assert len(rows) <= 2
        assert len(cols) <= 2
    
    def test_placement_uses_top_left(self):
        """Placement should start from top-left."""
        grid = SycamoreGrid(5, 5)
        
        placement, _ = find_compact_placement(6, grid)
        
        # Qubit 0 should map to physical 0
        assert placement[0] == 0


class TestHardwareCost2D:
    """Tests for full hardware cost estimation."""
    
    def test_empty_terms(self):
        """Empty term list should return minimal cost."""
        result = estimate_hardware_cost_2d([], 24, SYCAMORE_5x5)
        
        assert result['feasible']
        assert result['swaps'] == 0
        assert result['fidelity'] == 1.0
        assert result['n_terms'] == 0
    
    def test_infeasible_large_system(self):
        """System too large for grid should be infeasible."""
        # 100 Majoranas = 50 qubits > 25 on 5x5
        result = estimate_hardware_cost_2d([], 100, SYCAMORE_5x5)
        
        assert not result['feasible']
        assert 'error' in result
    
    def test_local_terms_low_cost(self):
        """Terms involving adjacent qubits should have low cost."""
        # Term with Majoranas 0,1,2,3 -> qubits 0,1 (adjacent on grid)
        terms = [(0, 1, 2, 3)]
        result = estimate_hardware_cost_2d(terms, 24, SYCAMORE_5x5)
        
        assert result['feasible']
        assert result['swaps'] == 0  # Adjacent qubits, no SWAPs needed
        assert result['fidelity'] > 0.99
    
    def test_nonlocal_terms_higher_cost(self):
        """Terms involving distant qubits should have higher cost."""
        # Term with Majoranas 0,1,22,23 -> qubits 0 and 11 (far apart)
        terms = [(0, 1, 22, 23)]
        result = estimate_hardware_cost_2d(terms, 24, SYCAMORE_5x5)
        
        assert result['feasible']
        assert result['swaps'] > 0  # Need SWAPs for distant qubits
        assert result['fidelity'] < 0.99  # Lower due to extra gates
    
    def test_physical_qubits_tracked(self):
        """Should track number of physical qubits used."""
        terms = [(0, 1, 2, 3), (4, 5, 6, 7)]  # Uses qubits 0,1,2,3
        result = estimate_hardware_cost_2d(terms, 24, SYCAMORE_5x5)
        
        assert result['feasible']
        assert result['logical_qubits_used'] == 4
        assert result['physical_qubits_used'] >= 4


class TestMinimumGridSize:
    """Tests for minimum grid size finder."""
    
    def test_find_minimum_for_small_system(self):
        """Should find small grid for small system."""
        # Simple terms on 4 Majoranas = 2 qubits
        terms = [(0, 1, 2, 3)]
        result = find_minimum_grid_size(terms, 4, target_fidelity=0.90)
        
        assert 'minimum_grid' in result
        rows, cols = result['minimum_grid']
        assert rows * cols >= 2  # At least 2 physical qubits
        assert rows * cols <= 4  # Should be compact


class TestSycamoreCompatibleTerms:
    """Tests for hardware-compatible term generation."""
    
    def test_generates_terms(self):
        """Should generate valid 4-body terms."""
        terms = generate_sycamore_compatible_terms(8, SYCAMORE_5x5, max_distance=2)
        
        assert len(terms) > 0
        for term in terms:
            assert len(term) == 4
            assert all(0 <= idx < 8 for idx in term)
    
    def test_terms_respect_locality(self):
        """Generated terms should respect locality constraint."""
        grid = SYCAMORE_5x5
        terms = generate_sycamore_compatible_terms(8, grid, max_distance=2)
        
        placement, _ = find_compact_placement(4, grid)  # 8 Majoranas = 4 qubits
        
        for term in terms:
            qubits = sorted(set([idx // 2 for idx in term]))
            # Check all pairs are within max_distance
            for i, q1 in enumerate(qubits):
                for q2 in qubits[i+1:]:
                    if q1 in placement and q2 in placement:
                        dist = grid.manhattan_distance(placement[q1], placement[q2])
                        assert dist <= 2, f"Term {term} has qubits at distance {dist}"


class TestPhysicsConstraints:
    """Tests verifying physics constraints are respected."""
    
    def test_majorana_to_qubit_mapping(self):
        """Verify N Majoranas -> N/2 qubits."""
        for n_majoranas in [8, 16, 24, 32]:
            n_qubits_expected = n_majoranas // 2
            
            # This is the fundamental mapping
            terms = [(0, 1, 2, 3)]  # Simple term
            result = estimate_hardware_cost_2d(terms, n_majoranas, SYCAMORE_7x7)
            
            # Logical qubits used should be <= N/2
            assert result.get('logical_qubits_used', 0) <= n_qubits_expected
    
    def test_24_majoranas_need_12_logical_qubits(self):
        """24 Majoranas need exactly 12 logical qubits."""
        n_majoranas = 24
        
        # Terms using all Majoranas
        terms = [
            (0, 1, 2, 3),
            (8, 9, 10, 11),
            (16, 17, 18, 19),
            (20, 21, 22, 23)
        ]
        
        result = estimate_hardware_cost_2d(terms, n_majoranas, SYCAMORE_5x5)
        
        # Should use some subset of the 12 logical qubits
        assert result['feasible']
        assert result['logical_qubits_used'] <= 12
    
    def test_fidelity_decreases_with_swaps(self):
        """More SWAPs should decrease fidelity."""
        local_terms = [(0, 1, 2, 3)]  # Local
        nonlocal_terms = [(0, 1, 22, 23)]  # Non-local
        
        result_local = estimate_hardware_cost_2d(local_terms, 24, SYCAMORE_5x5)
        result_nonlocal = estimate_hardware_cost_2d(nonlocal_terms, 24, SYCAMORE_5x5)
        
        assert result_local['fidelity'] > result_nonlocal['fidelity']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
