from pathlib import Path
import numpy as np
import h5py

DTYPE = np.dtype([
    ("day", "i4"), ("sku_code", "i2"), ("echelon_code", "i1"),
    ("demand", "f8"), ("order", "f8"), ("inventory", "f8"),
    ("backlog", "f8"), ("stockout", "f8")
])

def to_structured_array(movements):
    sku_map = {v:i for i,v in enumerate(sorted(movements.sku.unique()))}
    tier_map = {"Retailer":0, "Wholesaler":1, "Distributor":2, "Factory":3}
    arr = np.empty(len(movements), dtype=DTYPE)
    arr["day"] = movements.day.to_numpy()
    arr["sku_code"] = movements.sku.map(sku_map).to_numpy()
    arr["echelon_code"] = movements.echelon.map(tier_map).to_numpy()
    arr["demand"] = movements.demand.to_numpy()
    arr["order"] = movements.order.to_numpy()
    arr["inventory"] = movements.inventory.to_numpy()
    arr["backlog"] = movements.backlog.to_numpy()
    arr["stockout"] = movements.unmet.to_numpy()
    return arr, sku_map, tier_map

def persist_memmap(arr, path):
    path = Path(path)
    mm = np.memmap(path, dtype=arr.dtype, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    return str(path)

def persist_hdf5(arr, path, movements):
    with h5py.File(path, "w") as h5:
        h5.create_dataset("movement_records", data=arr, compression="gzip", chunks=True)
        meta = h5.create_group("metadata")
        meta.attrs["record_count"] = len(arr)
        meta.attrs["sku_count"] = int(movements.sku.nunique())
        meta.attrs["echelon_count"] = int(movements.echelon.nunique())
        for sku, group in movements.groupby("sku"):
            g = h5.create_group(f"sku/{sku}")
            g.create_dataset("daily_orders", data=group.pivot_table(
                index="day", columns="echelon", values="order", aggfunc="mean"
            ).fillna(0).to_numpy(), compression="gzip")
    return str(path)
