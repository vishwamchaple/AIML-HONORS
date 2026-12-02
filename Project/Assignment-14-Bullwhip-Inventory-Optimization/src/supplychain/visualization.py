from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

def create_plots(demand, movements, bullwhip, output_dir):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12,5))
    for sku, frame in demand.groupby("sku"):
        ax.plot(frame.day, frame.customer_demand, label=f"{sku} demand", alpha=.8)
    avg_orders = movements.groupby(["day","echelon"]).order.mean().reset_index()
    for tier in ["Retailer","Wholesaler","Distributor","Factory"]:
        f = avg_orders[avg_orders.echelon == tier]
        ax.plot(f.day, f.order, label=f"{tier} orders", alpha=.7)
    ax.set(title="Customer Demand and Orders Across Supply Chain",
           xlabel="Day", ylabel="Units")
    ax.legend(ncol=3, fontsize=8); fig.tight_layout()
    fig.savefig(out/"01_demand_and_orders.png", dpi=160); plt.close(fig)

    pivot = bullwhip.pivot(index="sku", columns="echelon", values="bullwhip_ratio")
    fig, ax = plt.subplots(figsize=(9,4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax)
    ax.set_title("Bullwhip Amplification Ratio by SKU and Echelon")
    fig.tight_layout(); fig.savefig(out/"02_bullwhip_heatmap.png", dpi=160); plt.close(fig)

    daily = movements.groupby(["day","echelon"]).agg(
        inventory=("inventory","mean"), stockout=("unmet","sum"),
        backlog=("backlog","mean")).reset_index()
    fig, axes = plt.subplots(2,1,figsize=(12,7), sharex=True)
    sns.lineplot(data=daily, x="day", y="inventory", hue="echelon", ax=axes[0])
    sns.lineplot(data=daily, x="day", y="stockout", hue="echelon", ax=axes[1])
    axes[0].set_title("Average On-Hand Inventory")
    axes[1].set_title("Unmet Demand / Stockouts")
    fig.tight_layout(); fig.savefig(out/"03_inventory_dashboard.png", dpi=160); plt.close(fig)
