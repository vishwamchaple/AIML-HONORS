# Multi-Echelon Supply Chain Bullwhip Effect & Inventory Optimization Engine

**Assignment 14 | Advanced Python for Machine Learning | 30-mark rubric**

A Python-only, reproducible project that simulates a four-tier supply chain
(Retailer → Wholesaler → Distributor → Factory), measures the Bullwhip Effect,
forecasts demand, optimizes (s, S) inventory policies, persists data out of core,
and provides optional PySpark and deep-learning components.

## What problem does it solve?

Small changes in customer demand can become much larger order swings upstream.
This is the Bullwhip Effect. Excessive order amplification causes overstocking,
stockouts, higher holding costs, and unstable production schedules.

This engine:
1. Generates reproducible multi-SKU customer demand.
2. Simulates inventory, replenishment lead times, backorders and stockouts at
   four supply-chain echelons.
3. Calculates variance-based Bullwhip Ratios at each echelon.
4. Fits a Patsy/statsmodels explanatory OLS model and a statsmodels VAR model.
5. Trains a leakage-conscious scikit-learn forecasting pipeline.
6. Calculates vectorized reorder-point/order-up-to (s, S) policies.
7. Uses Numba-compiled kernels where Numba is installed.
8. Persists movement data as NumPy structured arrays, memmap and HDF5.
9. Generates diagnostic charts and CSV reports.
10. Includes optional PySpark ETL/audit and PyTorch/FastAI forecasting modules.

## Python-only technology

No JavaScript, web frontend, SQL server, or external application is required.
The command-line runner is the main interface. All source code is Python.

## Quick start

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

python run_project.py
```

The core project uses NumPy, Pandas, SciPy, Patsy, statsmodels, scikit-learn,
Numba, h5py, Matplotlib and Seaborn. PySpark and deep learning dependencies
are optional because they are comparatively large.

```bash
pip install pyspark
pip install torch
# Optional FastAI integration:
pip install fastai
```

Then run optional stages:

```bash
python run_project.py --with-spark
python run_project.py --with-deep-learning
```

PySpark requires a compatible Java runtime in addition to the Python package.
The core project does not require Spark or Java.

## Project layout

```text
bullwhip_inventory_engine/
├── run_project.py
├── setup.py
├── requirements.txt
├── README.md
├── src/supplychain/
│   ├── __init__.py
│   ├── exceptions.py
│   ├── entities.py
│   ├── simulation.py
│   ├── analytics.py
│   ├── forecasting.py
│   ├── optimization.py
│   ├── storage.py
│   ├── visualization.py
│   ├── spark_etl.py
│   ├── deep_learning.py
│   └── pipeline.py
├── tests/test_core.py
├── data/
└── outputs/
```

## Main output files

- `outputs/daily_movements.csv`: daily SKU × echelon movement ledger.
- `outputs/bullwhip_summary.csv`: demand/order variance amplification.
- `outputs/forecast_metrics.csv`: chronological holdout forecast metrics.
- `outputs/inventory_policy.csv`: recommended reorder point and order-up-to level.
- `outputs/inventory_optimized.csv`: vectorized policy simulation output.
- `outputs/supply_chain_data.h5`: hierarchical HDF5 archive.
- `outputs/movements_memmap.dat`: disk-backed structured NumPy array.
- `outputs/01_demand_and_orders.png`: demand/order time series.
- `outputs/02_bullwhip_heatmap.png`: echelon amplification heatmap.
- `outputs/03_inventory_dashboard.png`: inventory and stockout diagnostics.

## Model design and assumptions

- The simulator is a deterministic-seed teaching model, not a production ERP.
- Each echelon uses an order-up-to target based on its demand history, lead time
  and safety-stock factor.
- Replenishment has a configurable positive lead time.
- Demand is served from on-hand inventory; unmet demand is recorded as backlog.
- Factory production is treated as the upstream supply source.
- The Bullwhip Ratio is `Var(upstream orders) / Var(customer demand)`.
- A ratio above 1 indicates amplification; below 1 indicates variance damping.
- The forecasting experiment uses chronological splitting, never random
  shuffling of time-series rows.
- The inventory optimizer is an educational policy comparison. It should be
  tuned with real costs, service-level targets and operational constraints
  before real-world deployment.

## Reproducibility

The default seed is 42. Change `--seed` to reproduce a different demand path.
All generated sample data is synthetic and contains no personal information.

## Rubric mapping

| Rubric area | Implementation |
|---|---|
| Unit I: OOP, file I/O, exceptions, Pandas | `entities.py`, `simulation.py`, `pipeline.py` |
| Unit II: Patsy, statsmodels, scikit-learn | `analytics.py`, `forecasting.py` |
| Unit III: NumPy, broadcasting, Numba | `optimization.py` |
| Unit IV: structured arrays, memmap, HDF5, plots | `storage.py`, `visualization.py` |
| Unit V: PySpark, wheel packaging, deep learning | `spark_etl.py`, `setup.py`, `deep_learning.py` |

## Testing

```bash
pytest -q
```

The tests cover the four-echelon structure, nonnegative inventory, Bullwhip
metrics, inventory policy shape and persistence. Optional components are
tested only when their dependencies are installed.

## Viva explanation in one minute

"Our project models a four-level supply chain. It starts with customer demand
at the retailer and simulates replenishment orders moving upstream through the
wholesaler, distributor and factory. It calculates the Bullwhip Ratio to
quantify demand amplification. We then use statistical models and machine
learning to forecast demand, and a vectorized (s, S) policy to recommend
replenishment quantities. NumPy, Numba, memmap and HDF5 make computation and
storage efficient. PySpark provides a distributed audit path, while PyTorch
implements a multi-horizon forecasting model. The final comparison focuses on
lower inventory variance, stockouts and holding cost without sacrificing
service level."

## Local web dashboard (Streamlit)

The project now includes an interactive local dashboard in `app.py`. It uses
Streamlit and Plotly while reusing the existing Python simulation and ML
pipeline. The dashboard does **not** start PySpark; Spark remains an optional
separate audit stage and is disabled by default. This avoids the Windows
`HADOOP_HOME` / `winutils.exe` error during normal runs.

Install the dashboard dependencies and compatible Pandas version:

```bash
python -m pip install -r requirements.txt
```

Start the dashboard from the project root:

```bash
python -m streamlit run app.py
```

Then open `http://localhost:8501` in your browser. You can also double-click
`run_dashboard.bat` on Windows after installing the requirements.

The sidebar lets you choose the simulation horizon and random seed, then run
the core pipeline. Available sections include Executive Overview, Bullwhip
Analysis, Demand Forecasting, Inventory Optimization and Data Explorer.

### Windows and optional PySpark

The normal project and dashboard do not need Hadoop or PySpark. Do not pass
`--with-spark` unless Java and the required Hadoop Windows utilities are
configured. The optional Spark audit is intentionally kept separate from the
core Python workflow.
