"""Optional PySpark ETL and audit. Requires pyspark and a compatible Java runtime."""

def run_spark_audit(csv_path, output_dir):
    try:
        from pyspark.sql import SparkSession, Window
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise RuntimeError("Install pyspark to run the distributed audit: pip install pyspark") from exc

    spark = (SparkSession.builder.appName("SupplyChainInventoryAudit")
             .master("local[*]").getOrCreate())
    try:
        df = spark.read.option("header", True).option("inferSchema", True).csv(csv_path)
        required = {"day","sku","echelon","demand","order","inventory","backlog","unmet"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Movement file missing columns: {sorted(missing)}")
        w = Window.partitionBy("sku","echelon").orderBy("day")
        audited = (df.withColumn("previous_order", F.lag("order").over(w))
                   .withColumn("order_change", F.col("order")-F.coalesce(F.col("previous_order"),F.lit(0.0)))
                   .withColumn("negative_inventory_flag", F.col("inventory") < 0)
                   .withColumn("stockout_flag", F.col("unmet") > 0))
        summary = audited.groupBy("sku","echelon").agg(
            F.avg("order").alias("mean_order"),
            F.var_samp("order").alias("order_variance"),
            F.sum(F.col("stockout_flag").cast("int")).alias("stockout_days"),
            F.max("inventory").alias("peak_inventory")
        )
        summary.write.mode("overwrite").option("header", True).csv(output_dir)
        print("Spark physical plan:")
        summary.explain(mode="formatted")
        return summary
    finally:
        spark.stop()
