from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from collections import deque
from .exceptions import StockoutException, InvalidLeadTimeError

@dataclass
class Shipment:
    arrival_day: int
    quantity: float

@dataclass
class Echelon(ABC):
    name: str
    lead_time: int
    initial_inventory: float
    holding_cost: float = 0.15
    stockout_cost: float = 2.0
    inventory: float = field(init=False)
    backlog: float = field(default=0.0, init=False)
    pipeline: deque = field(default_factory=deque, init=False)

    def __post_init__(self):
        if self.lead_time < 1:
            raise InvalidLeadTimeError(f"{self.name}: lead_time must be >= 1")
        if self.initial_inventory < 0:
            raise ValueError("initial_inventory cannot be negative")
        self.inventory = float(self.initial_inventory)

    def receive(self, day: int) -> float:
        arrived = 0.0
        while self.pipeline and self.pipeline[0].arrival_day <= day:
            arrived += self.pipeline.popleft().quantity
        self.inventory += arrived
        return arrived

    def fulfill(self, demand: float) -> tuple[float, float]:
        demand = max(0.0, float(demand)) + self.backlog
        shipped = min(self.inventory, demand)
        self.inventory -= shipped
        unmet = demand - shipped
        self.backlog = unmet
        if unmet > 0:
            raise StockoutException(self.name, unmet, shipped)
        return shipped, unmet

    def schedule_replenishment(self, day: int, quantity: float):
        quantity = max(0.0, float(quantity))
        if quantity:
            self.pipeline.append(Shipment(day + self.lead_time, quantity))

    @abstractmethod
    def target_stock(self, mean_demand: float, std_demand: float) -> float:
        raise NotImplementedError

    def replenishment_order(self, mean_demand: float, std_demand: float) -> float:
        inventory_position = self.inventory + sum(x.quantity for x in self.pipeline) - self.backlog
        return max(0.0, self.target_stock(mean_demand, std_demand) - inventory_position)

@dataclass
class Retailer(Echelon):
    def target_stock(self, mean_demand, std_demand):
        return mean_demand * self.lead_time + 1.65 * std_demand * (self.lead_time ** 0.5)

@dataclass
class Wholesaler(Echelon):
    def target_stock(self, mean_demand, std_demand):
        return mean_demand * self.lead_time + 1.80 * std_demand * (self.lead_time ** 0.5)

@dataclass
class Distributor(Echelon):
    def target_stock(self, mean_demand, std_demand):
        return mean_demand * self.lead_time + 1.96 * std_demand * (self.lead_time ** 0.5)

@dataclass
class Factory(Echelon):
    production_capacity: float = 500.0

    def target_stock(self, mean_demand, std_demand):
        return mean_demand * self.lead_time + 2.05 * std_demand * (self.lead_time ** 0.5)

    def produce(self, quantity: float) -> float:
        return min(max(0.0, quantity), self.production_capacity)
