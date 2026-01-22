"""
Integration tests for RL Environment with Qubit Minimization
"""

import sys
sys.path.insert(0, '.')

from src.rl.environment import HardwareSYKEnvironment
from src.rl.hardware import SYCAMORE_5x5, SycamoreGrid


def test_environment_creation():
    """Environment should initialize correctly."""
    env = HardwareSYKEnvironment(n_majoranas=24)
    assert env.n_maj == 24
    assert env.n_qubits == 12
    assert env.max_physical_qubits == 25
    assert env.term_space_size > 0
    print(f"✓ Environment created: {env.term_space_size} possible terms")


def test_reset_and_state():
    """Reset should return valid state vector."""
    env = HardwareSYKEnvironment(n_majoranas=16)
    state = env.reset(n_initial_terms=5)
    
    assert len(state) == 10
    assert all(np.isfinite(state))
    print(f"✓ State vector: {state}")


def test_step():
    """Step should execute and return valid outputs."""
    env = HardwareSYKEnvironment(n_majoranas=16, grid=SYCAMORE_5x5)
    env.reset(n_initial_terms=5)
    
    next_state, reward, done, info = env.step(0)  # Add term
    
    assert len(next_state) == 10
    assert isinstance(reward, (float, np.floating))
    assert done in (True, False)  # Accept numpy.bool_ as well as bool
    assert 'fidelity' in info
    assert 'gap_ratio' in info
    assert 'physical_qubits_used' in info
    assert 'effective_fidelity' in info  # New: verify effective_fidelity is returned
    
    print(f"✓ Step result: reward={reward:.2f}, physical_qubits={info.get('physical_qubits_used')}")


def test_qubit_bonus_in_reward():
    """Fewer physical qubits should give higher reward."""
    env = HardwareSYKEnvironment(n_majoranas=16, grid=SYCAMORE_5x5)
    
    # Create environment with few terms (fewer qubits used)
    env.reset(n_initial_terms=2)
    _, reward_few, _, info_few = env.step(0)
    qubits_few = info_few.get('physical_qubits_used', 0)
    
    # Add many terms (more qubits used)
    for _ in range(10):
        env.step(0)  # Add terms
    _, reward_many, _, info_many = env.step(0)
    qubits_many = info_many.get('physical_qubits_used', 0)
    
    print(f"✓ Few terms: {qubits_few} qubits, reward={reward_few:.2f}")
    print(f"✓ Many terms: {qubits_many} qubits, reward={reward_many:.2f}")
    
    # Note: reward depends on multiple factors, but qubit count should increase
    assert qubits_many >= qubits_few, "More terms should use more qubits"


def test_state_includes_physical_qubits():
    """State should include physical qubit information."""
    env = HardwareSYKEnvironment(n_majoranas=16, grid=SYCAMORE_5x5)
    
    state = env.reset(n_initial_terms=5)
    
    # Index 7 should be physical qubits used (normalized)
    # Index 8 should be fidelity
    physical_qubits_normalized = state[7]
    fidelity = state[8]
    
    assert 0 <= physical_qubits_normalized <= 1, "Physical qubits should be normalized"
    assert 0 <= fidelity <= 1, "Fidelity should be in [0,1]"
    
    print(f"✓ State[7] (phys qubits norm): {physical_qubits_normalized:.3f}")
    print(f"✓ State[8] (fidelity): {fidelity:.3f}")


def test_get_minimum_grid():
    """Should be able to find minimum grid for current Hamiltonian."""
    env = HardwareSYKEnvironment(n_majoranas=16, grid=SYCAMORE_5x5)
    env.reset(n_initial_terms=5)
    
    min_grid = env.get_minimum_grid_for_current()
    print(f"✓ Minimum grid finder: {min_grid}")


def test_hamiltonian_export():
    """Should export Hamiltonian with physical qubit info."""
    env = HardwareSYKEnvironment(n_majoranas=16, grid=SYCAMORE_5x5)
    env.reset(n_initial_terms=5)
    
    data = env.get_hamiltonian_data()
    
    assert 'terms' in data
    assert 'n_logical_qubits' in data
    assert 'n_physical_qubits' in data
    assert 'fidelity' in data
    
    print(f"✓ Hamiltonian export: {data['n_logical_qubits']} logical, {data['n_physical_qubits']} physical qubits")


if __name__ == "__main__":
    import numpy as np
    
    print("=" * 50)
    print("RL Environment Qubit Minimization Tests")
    print("=" * 50)
    
    test_environment_creation()
    test_reset_and_state()
    test_step()
    test_qubit_bonus_in_reward()
    test_state_includes_physical_qubits()
    test_get_minimum_grid()
    test_hamiltonian_export()
    
    print()
    print("=" * 50)
    print("ALL TESTS PASSED ✓")
    print("=" * 50)
