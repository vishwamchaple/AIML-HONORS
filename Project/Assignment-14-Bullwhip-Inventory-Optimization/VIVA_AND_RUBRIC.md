# Viva preparation and final rubric checklist

## Explain the Bullwhip Effect
The Bullwhip Effect is the increase in order variability as customer demand
signals move upstream from retailer to wholesaler, distributor and factory.
The project measures it using the ratio of order variance to customer-demand
variance. Values greater than one indicate amplification.

## Explain the inventory policy
The reorder point is:
`s = mean_demand × lead_time + z × demand_std × sqrt(lead_time)`

The order-up-to level is:
`S = mean_demand × (lead_time + review_period) + safety_stock`

When inventory position falls to or below `s`, the policy orders enough to
raise the position toward `S`.

## Rubric checklist
- [ ] Four Python echelon classes and abstract base class.
- [ ] Custom `StockoutException`, validation exceptions and exception-safe inputs.
- [ ] Pandas merge, melt, pivot and aggregation pipeline.
- [ ] Patsy formula design matrix and statsmodels OLS diagnostics.
- [ ] statsmodels VAR model.
- [ ] Chronological scikit-learn forecasting pipeline and holdout metrics.
- [ ] NumPy SKU × echelon × day tensor and broadcasting.
- [ ] Numba-compiled safety-stock and (s,S) simulation kernels.
- [ ] Structured NumPy dtype.
- [ ] `np.memmap` disk-backed persistence.
- [ ] HDF5 compressed hierarchical storage.
- [ ] Matplotlib/Seaborn diagnostic plots.
- [ ] PySpark lag/window ETL and audit with physical-plan inspection.
- [ ] Package metadata (`setup.py`) so the audit module can be installed as a wheel.
- [ ] PyTorch multi-horizon LSTM forecaster.
- [ ] FastAI availability/integration check.
- [ ] Run tests and retain screenshots/logs as evidence.

## Important honesty note
The optional Spark and PyTorch stages must actually be run in an environment
where their dependencies are installed before claiming they were executed.
A source file alone is not proof of a successful distributed or deep-learning run.
