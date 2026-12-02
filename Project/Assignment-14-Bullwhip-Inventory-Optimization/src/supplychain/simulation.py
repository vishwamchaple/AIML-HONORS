from __future__ import annotations
import numpy as np
import pandas as pd
from .entities import Retailer, Wholesaler, Distributor, Factory
from .exceptions import DataValidationError, StockoutException

TIERS = ("Retailer", "Wholesaler", "Distributor", "Factory")

class SupplyChainSimulator:
    """Four-tier, multi-SKU discrete-time supply-chain simulator."""

    def __init__(self, skus=None, days=180, seed=42, base_demand=None):
        self.skus = list(skus or ["SKU-A", "SKU-B", "SKU-C"])
        self.days = int(days)
        self.seed = int(seed)
        if self.days < 40:
            raise ValueError("Use at least 40 days for forecasting and diagnostics.")
        self.rng = np.random.default_rng(self.seed)
        self.base_demand = base_demand or {s: 30 + 10*i for i, s in enumerate(self.skus)}
        self.echelons = {
            "Retailer": Retailer("Retailer", 2, 100),
            "Wholesaler": Wholesaler("Wholesaler", 3, 180),
            "Distributor": Distributor("Distributor", 4, 300),
            "Factory": Factory("Factory", 2, 500),
        }

    def generate_customer_demand(self):
        rows = []
        for sku in self.skus:
            base = float(self.base_demand[sku])
            level = base
            for day in range(self.days):
                seasonal = 1.0 + 0.18*np.sin(2*np.pi*day/30.0)
                shock = self.rng.normal(0, base*0.12)
                if day in (45, 46, 47, 110, 111):
                    shock += base*0.65
                demand = max(0.0, level*seasonal + shock)
                rows.append((day, sku, demand))
        return pd.DataFrame(rows, columns=["day", "sku", "customer_demand"])

    def run(self):
        demand_df = self.generate_customer_demand()
        demand_lookup = demand_df.set_index(["day", "sku"])["customer_demand"]
        rows = []
        # Separate state per SKU and tier, avoiding cross-SKU inventory contamination.
        states = {}
        for sku in self.skus:
            states[sku] = {
                "Retailer": Retailer("Retailer", 2, 100),
                "Wholesaler": Wholesaler("Wholesaler", 3, 180),
                "Distributor": Distributor("Distributor", 4, 300),
                "Factory": Factory("Factory", 2, 500),
            }
        history = {sku: [] for sku in self.skus}

        for day in range(self.days):
            for sku in self.skus:
                customer_demand = float(demand_lookup.loc[(day, sku)])
                chain = states[sku]
                mean_d = float(np.mean(history[sku][-28:])) if history[sku] else self.base_demand[sku]
                std_d = float(np.std(history[sku][-28:], ddof=1)) if len(history[sku]) > 1 else mean_d*0.15

                # Orders propagate upstream on the same day; physical replenishment
                # still respects each tier's lead time.
                tier_demands = {
                    "Retailer": customer_demand,
                    "Wholesaler": 0.0,
                    "Distributor": 0.0,
                    "Factory": 0.0,
                }
                previous_order = customer_demand
                daily_records = {}
                for tier_name in TIERS:
                    tier = chain[tier_name]
                    received = tier.receive(day)
                    tier_demands[tier_name] = previous_order
                    try:
                        shipped, unmet = tier.fulfill(previous_order)
                    except StockoutException as exc:
                        # Catch the domain exception, preserve backlog, and continue the simulation.
                        shipped = exc.shipped
                        unmet = exc.unmet
                    order_qty = tier.replenishment_order(mean_d, std_d)
                    if tier_name == "Factory":
                        order_qty = tier.produce(order_qty)
                        # Factory is supplied by production; record production as order.
                    tier.schedule_replenishment(day, order_qty)
                    daily_records[tier_name] = {
                        "demand": previous_order,
                        "received": received,
                        "shipped": shipped,
                        "unmet": unmet,
                        "order": order_qty,
                        "inventory": tier.inventory,
                        "backlog": tier.backlog,
                        "pipeline": sum(x.quantity for x in tier.pipeline),
                        "lead_time": tier.lead_time,
                        "rolling_demand_variance": float(std_d ** 2),
                    }
                    previous_order = order_qty
                history[sku].append(customer_demand)
                for tier_name, record in daily_records.items():
                    rows.append({
                        "day": day, "sku": sku, "echelon": tier_name,
                        "customer_demand": customer_demand, **record,
                        "holding_cost": record["inventory"] * chain[tier_name].holding_cost,
                        "stockout_cost": record["unmet"] * chain[tier_name].stockout_cost,
                    })

        result = pd.DataFrame(rows)
        if result.empty or result[["day", "sku", "echelon"]].isna().any().any():
            raise DataValidationError("Simulation produced invalid movement records.")
        return demand_df, result
