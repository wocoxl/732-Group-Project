"""Build calendar-month averages and totals from monthly reliability Parquet."""

import argparse

from pyspark.sql import SparkSession, functions as F

from result_tables import read_result


RATE_COUNTS = {
    "on_time_pct": "on_time_count",
    "cancellation_pct": "cancelled_count",
    "diversion_pct": "diverted_count",
    "delayed_pct": "delayed_count",
    "unknown_outcome_pct": "unknown_outcome_count",
}


def average_month(monthly, entity):
    return monthly.groupBy("month", entity).agg(
        F.countDistinct("year").alias("years_observed"),
        F.avg("flight_count").alias("avg_flight_count"),
        *[
            F.avg(column).alias(f"avg_{column}")
            for column in (*RATE_COUNTS.values(), *RATE_COUNTS)
        ],
    ).orderBy("month", F.desc("avg_on_time_pct"), entity)


def total(monthly, entity):
    counts = monthly.groupBy(entity).agg(
        F.count("*").alias("months_observed"),
        *[
            F.sum(column).alias(column)
            for column in (
                "flight_count", *RATE_COUNTS.values(),
                "unknown_cancellation_count", "unknown_diversion_count",
            )
        ],
    )
    return counts.withColumns({
        rate: 100.0 * F.col(count) / F.col("flight_count")
        for rate, count in RATE_COUNTS.items()
    }).orderBy(F.desc("on_time_pct"), entity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Reliability output root (Parquet or legacy CSV)")
    parser.add_argument("--output", required=True, help="Directory for the four Parquet tables")
    args = parser.parse_args()
    spark = SparkSession.builder.appName("Reliability Tables 2021–2025").getOrCreate()
    try:
        monthly = {}
        for entity in ("airline", "airport", "route"):
            monthly[entity] = (
                read_result(spark, f"{args.input.rstrip('/')}/monthly/{entity}")
                .filter(F.col("year").between(2021, 2025))
                .withColumnRenamed("entity_id", entity)
            )

        tables = {
            "2.1 airline avg month": average_month(monthly["airline"], "airline"),
            "2.2 airport avg month": average_month(monthly["airport"], "airport"),
            "2.3 airport total": total(monthly["airport"], "airport"),
            "2.4 route total": total(monthly["route"], "route"),
        }
        for name, table in tables.items():
            path = f"{args.output.rstrip('/')}/{name}"
            table.write.parquet(path)
            print(f"{name}: {spark.read.parquet(path).count():,} rows", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
