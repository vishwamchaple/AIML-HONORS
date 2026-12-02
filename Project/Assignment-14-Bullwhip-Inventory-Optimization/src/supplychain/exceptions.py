class SupplyChainError(Exception):
    """Base exception for supply-chain domain errors."""

class StockoutException(SupplyChainError):
    """Raised when a tier cannot fully satisfy requested demand."""
    def __init__(self, tier, unmet, shipped=0.0):
        self.tier = tier
        self.unmet = float(unmet)
        self.shipped = float(shipped)
        super().__init__(f"{tier} stockout: {unmet:.2f} units unmet")

class InvalidLeadTimeError(SupplyChainError):
    """Raised when a replenishment lead time is not positive."""

class DataValidationError(SupplyChainError):
    """Raised when input data violates the project schema."""
