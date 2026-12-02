import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from supplychain.simulation import SupplyChainSimulator
from supplychain.analytics import bullwhip_summary
from supplychain.optimization import vectorized_ss_policy, simulate_ss_policy
from supplychain.storage import to_structured_array

def test_four_tier_simulation():
    demand, moves = SupplyChainSimulator(days=60, seed=7).run()
    assert set(moves.echelon.unique()) == {"Retailer","Wholesaler","Distributor","Factory"}
    assert moves.inventory.ge(0).all()
    assert len(demand) == 60*3

def test_bullwhip_metrics_are_finite():
    _, moves = SupplyChainSimulator(days=60, seed=7).run()
    summary = bullwhip_summary(moves)
    assert len(summary) == 12
    assert summary.bullwhip_ratio.notna().all()

def test_vectorized_policy_shapes():
    x = np.ones((3,4,60), dtype=float)
    s, S, safety = vectorized_ss_policy(x, np.array([2,3,4,2]))
    assert s.shape == (3,4)
    assert S.shape == (3,4)
    assert (S >= s).all()

def test_structured_storage():
    _, moves = SupplyChainSimulator(days=60, seed=7).run()
    arr, _, _ = to_structured_array(moves)
    assert arr.dtype.names is not None
    assert len(arr) == len(moves)
