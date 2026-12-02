import numpy as np
import pandas as pd

try:
    from numba import njit, guvectorize, float64
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def wrap(fn): return fn
        return wrap
    def guvectorize(*args, **kwargs):
        def wrap(fn): return fn
        return wrap

@njit(cache=True)
def safety_stock_kernel(mean_demand, std_demand, lead_time, z_score):
    return z_score * std_demand * np.sqrt(lead_time)

@njit(cache=True)
def inventory_position_kernel(on_hand, on_order, backorders):
    return on_hand + on_order - backorders

if NUMBA_AVAILABLE:
    @guvectorize([(float64[:], float64, float64[:])], '(n),()->(n)', nopython=True)
    def stochastic_lead_time_kernel(demand_path, lead_time, output):
        # One output path per input demand path; lead time is represented as a scalar.
        delay = max(1, int(lead_time))
        for i in range(demand_path.shape[0]):
            source = i - delay
            output[i] = demand_path[source] if source >= 0 else 0.0
else:
    def stochastic_lead_time_kernel(demand_path, lead_time):
        delay = max(1, int(lead_time))
        return np.concatenate((np.zeros(delay), np.asarray(demand_path)[:-delay]))[:len(demand_path)]

def vectorized_ss_policy(demand_tensor, lead_times, z_score=1.65, review_period=1):
    """Demand tensor shape: (SKU, echelon, day). Returns s, S arrays by SKU/echelon."""
    x = np.asarray(demand_tensor, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError("demand_tensor must have shape (SKU, echelon, day)")
    mean = np.mean(x, axis=2)
    std = np.std(x, axis=2, ddof=1)
    lt = np.asarray(lead_times, dtype=np.float64)[None, :]
    safety = z_score * std * np.sqrt(lt)
    reorder_point = mean * lt + safety
    order_up_to = mean * (lt + review_period) + safety
    return reorder_point, order_up_to, safety

@njit(cache=True)
def simulate_ss_policy(demand, reorder_point, order_up_to, lead_time):
    """Single SKU/tier inventory policy simulation; returns inventory and order arrays."""
    n = len(demand)
    inventory = np.zeros(n, dtype=np.float64)
    orders = np.zeros(n, dtype=np.float64)
    stockouts = np.zeros(n, dtype=np.float64)
    on_hand = float(order_up_to)
    pipeline = np.zeros(n + lead_time + 2, dtype=np.float64)
    for t in range(n):
        if t + 1 < len(pipeline):
            on_hand += pipeline[t]
        served = min(on_hand, demand[t])
        stockouts[t] = demand[t] - served
        on_hand -= served
        position = on_hand + np.sum(pipeline[t+1:t+lead_time+1])
        if position <= reorder_point:
            qty = max(0.0, order_up_to - position)
            orders[t] = qty
            arrival = t + lead_time
            if arrival < len(pipeline):
                pipeline[arrival] += qty
        inventory[t] = on_hand
    return inventory, orders, stockouts

def optimize_all_skus(demand: pd.DataFrame, movements: pd.DataFrame):
    import pandas as pd
    sku_names = sorted(demand.sku.unique())
    tiers = ["Retailer", "Wholesaler", "Distributor", "Factory"]
    tensor = np.zeros((len(sku_names), len(tiers), demand.day.nunique()), dtype=np.float64)
    for i, sku in enumerate(sku_names):
        series = demand[demand.sku == sku].sort_values("day").customer_demand.to_numpy()
        tensor[i, :, :] = series[None, :]
    lead_times = np.array([2, 3, 4, 2], dtype=np.float64)
    s, S, safety = vectorized_ss_policy(tensor, lead_times)
    rows = []
    sim_rows = []
    for i, sku in enumerate(sku_names):
        for j, tier in enumerate(tiers):
            rows.append({"sku": sku, "echelon": tier, "reorder_point_s": s[i,j],
                         "order_up_to_S": S[i,j], "safety_stock": safety[i,j],
                         "lead_time": lead_times[j]})
            # Apply same SKU demand to each tier to compare the policy response consistently.
            inv, order, lost = simulate_ss_policy(tensor[i,j], s[i,j], S[i,j], int(lead_times[j]))
            for day, (iv, oq, so) in enumerate(zip(inv, order, lost)):
                sim_rows.append({"day": day, "sku": sku, "echelon": tier,
                                 "optimized_inventory": iv, "optimized_order": oq,
                                 "optimized_stockout": so})
    return pd.DataFrame(rows), pd.DataFrame(sim_rows)
