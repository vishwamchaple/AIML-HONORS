from pathlib import Path
import pandas as pd
from .simulation import SupplyChainSimulator
from .analytics import bullwhip_summary, build_patsy_ols, fit_var, reshape_movement_data
from .forecasting import train_sklearn_forecaster
from .optimization import optimize_all_skus, NUMBA_AVAILABLE
from .storage import to_structured_array, persist_memmap, persist_hdf5
from .visualization import create_plots

def run_pipeline(output_dir="outputs", days=180, seed=42,
                 with_spark=False, with_deep_learning=False):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    sim = SupplyChainSimulator(days=days, seed=seed)
    demand, movements = sim.run()
    demand.to_csv(out/"customer_demand.csv", index=False)
    movements.to_csv(out/"daily_movements.csv", index=False)

    bullwhip = bullwhip_summary(movements)
    bullwhip.to_csv(out/"bullwhip_summary.csv", index=False)
    joined, long, wide = reshape_movement_data(movements)
    long.to_csv(out/"movement_long.csv", index=False)

    ols = build_patsy_ols(movements)
    (out/"patsy_ols_summary.txt").write_text(ols.summary().as_text(), encoding="utf-8")
    var = fit_var(movements)
    (out/"var_summary.txt").write_text(str(var.summary()), encoding="utf-8")

    metric_frames, forecast_frames = [], []
    for sku in sorted(demand.sku.unique()):
        _, metrics, forecast = train_sklearn_forecaster(demand, sku)
        metric_frames.append(metrics); forecast_frames.append(forecast.assign(sku=sku))
    forecast_metrics = pd.concat(metric_frames, ignore_index=True)
    forecast_metrics.to_csv(out/"forecast_metrics.csv", index=False)
    pd.concat(forecast_frames, ignore_index=True).to_csv(out/"forecast_predictions.csv", index=False)

    policy, optimized = optimize_all_skus(demand, movements)
    policy.to_csv(out/"inventory_policy.csv", index=False)
    optimized.to_csv(out/"inventory_optimized.csv", index=False)

    arr, sku_map, tier_map = to_structured_array(movements)
    persist_memmap(arr, out/"movements_memmap.dat")
    persist_hdf5(arr, out/"supply_chain_data.h5", movements)
    create_plots(demand, movements, bullwhip, out)

    if with_spark:
        from .spark_etl import run_spark_audit
        run_spark_audit(str(out/"daily_movements.csv"), str(out/"spark_audit"))

    if with_deep_learning:
        from .deep_learning import (train_torch_forecaster, train_fastai_forecaster,
                                    fastai_compatibility_check)
        dl_rows = []
        for sku in sorted(demand.sku.unique()):
            _, result, _, _ = train_torch_forecaster(demand, sku)
            dl_rows.append(result)
        pd.DataFrame(dl_rows).to_csv(out/"pytorch_metrics.csv", index=False)
        fastai_status = fastai_compatibility_check()
        (out/"fastai_status.txt").write_text(str(fastai_status), encoding="utf-8")
        if fastai_status.get("available"):
            fastai_rows = []
            for sku in sorted(demand.sku.unique()):
                _, result = train_fastai_forecaster(demand, sku)
                fastai_rows.append(result)
            pd.DataFrame(fastai_rows).to_csv(out/"fastai_metrics.csv", index=False)

    print("\n=== PROJECT RUN COMPLETE ===")
    print(f"Days: {days} | SKUs: {demand.sku.nunique()} | Movement rows: {len(movements)}")
    print(f"Numba acceleration available: {NUMBA_AVAILABLE}")
    print("\nBullwhip summary:")
    print(bullwhip.round(3).to_string(index=False))
    print("\nForecast metrics:")
    print(forecast_metrics.round(3).to_string(index=False))
    print(f"\nAll outputs saved to: {out.resolve()}")
    return {"demand": demand, "movements": movements, "bullwhip": bullwhip,
            "forecast_metrics": forecast_metrics, "policy": policy, "optimized": optimized}
