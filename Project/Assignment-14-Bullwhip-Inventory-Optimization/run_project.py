import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from supplychain.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Bullwhip and Inventory Optimization Engine")
    parser.add_argument("--days", type=int, default=180, help="Number of simulation days")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--output", default="outputs", help="Directory for generated reports")
    parser.add_argument(
        "--with-spark",
        action="store_true",
        default=False,
        help="Run optional PySpark audit (requires Java and Hadoop/Windows winutils configuration)",
    )
    parser.add_argument(
        "--with-deep-learning",
        action="store_true",
        default=False,
        help="Run optional PyTorch/FastAI forecasting stage",
    )
    args = parser.parse_args()

    if args.with_spark and sys.platform == "win32":
        import os
        if not os.environ.get("HADOOP_HOME"):
            parser.error(
                "PySpark audit on Windows needs HADOOP_HOME configured with compatible winutils.exe. "
                "Run without --with-spark for the core project and web dashboard."
            )

    run_pipeline(
        output_dir=args.output,
        days=args.days,
        seed=args.seed,
        with_spark=args.with_spark,
        with_deep_learning=args.with_deep_learning,
    )


if __name__ == "__main__":
    main()
