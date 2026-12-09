"""Read BTS CSVs, call the flight cleaning helpers, and save curated Parquet."""

import argparse

from pyspark.sql import Observation, SparkSession, functions as F

from clean_flights import (
    DOUBLE_FIELDS, FLAG_FIELDS, INTEGER_FIELDS, REQUIRED_FIELDS,
    normalize_strings, quoted, standardize_headers,
)


def s3a_path(path):
    return "s3a://" + path[len("s3://"):] if path.startswith("s3://") else path

def try_cast(name, data_type):
    return F.expr(f"try_cast(`{name}` AS {data_type})")


def clock_minutes(column):
    """hhmm local clock (e.g. 1305) -> minutes after midnight; 2400 -> 1440; invalid -> NULL."""
    clock = F.col(column)
    hours, minutes = F.floor(clock / 100), clock % 100
    return F.when(
        clock.between(0, 2359) & minutes.between(0, 59), hours * 60 + minutes
    ).when(clock == 2400, 1440)


def transform(raw):
    raw = standardize_headers(raw)
    raw = raw.drop(*[c for c in raw.columns if c.startswith("_c") and c[2:].isdigit()])
    missing = sorted(set(REQUIRED_FIELDS) - set(raw.columns))
    if missing:
        raise ValueError("Missing BTS columns: " + ", ".join(missing))

    types = dict.fromkeys(INTEGER_FIELDS, "int")
    types.update(dict.fromkeys(DOUBLE_FIELDS + FLAG_FIELDS, "double"))
    df = normalize_strings(raw).select(*[
        (try_cast(name, types[name]) if name in types else quoted(name)).alias(   # FIX 1
            {"Year": "bts_year", "Month": "bts_month"}.get(name, name)
        )
        for name in raw.columns
    ])
    df = df.withColumn("flight_date", try_cast("FlightDate", "date"))             # FIX 1
    day = F.col("flight_date")
    month = F.month(day)
    weekday = F.dayofweek(day)
    cancelled, diverted = F.col("Cancelled"), F.col("Diverted")
    completed = (cancelled == 0) & (diverted == 0)
    departure_minutes = clock_minutes("CRSDepTime")
    minute = F.expr("INTERVAL 1 MINUTE")
    scheduled_departure = day.cast("timestamp_ntz") + departure_minutes.cast("long") * minute

    arrival_minutes = clock_minutes("CRSArrTime")
    elapsed = F.coalesce(F.col("CRSElapsedTime"), F.lit(0))
    days_later = F.round((departure_minutes + elapsed - arrival_minutes) / 1440).cast("int")
    scheduled_arrival = (F.date_add(day, days_later).cast("timestamp_ntz")
                         + arrival_minutes.cast("long") * minute)

    season = (
        F.when(month.isin(12, 1, 2), "winter")
        .when(month.isin(3, 4, 5), "spring")
        .when(month.isin(6, 7, 8), "summer")
        .when(month.isin(9, 10, 11), "fall")
    )
    return df.withColumns({
        "year": F.coalesce(F.year(day), F.col("bts_year")),
        "month": F.coalesce(month, F.col("bts_month")),
        "route": F.concat("Origin", F.lit("-"), "Dest"),
        "season": season,
        "day_of_week": weekday,
        "is_weekend": weekday.isin(1, 7),
        "is_cancelled": cancelled == 1,
        "is_diverted": diverted == 1,
        "is_completed": completed,
        "is_departure_delayed_15": F.when(completed, F.col("DepDelayMinutes") >= 15),
        "is_arrival_delayed_15": F.when(completed, F.col("ArrDelayMinutes") >= 15),
        "scheduled_departure_hour": F.hour(scheduled_departure),
        "scheduled_departure_ts": scheduled_departure,
        "scheduled_arrival_ts": scheduled_arrival,
        "actual_departure_local_ts": scheduled_departure + try_cast("DepDelay", "long") * minute,  # FIX 1
        "actual_arrival_local_ts": scheduled_arrival + try_cast("ArrDelay", "long") * minute,      # FIX 1
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Extracted BTS CSV path or glob")
    parser.add_argument("--output", required=True, help="Partitioned Parquet output directory")
    parser.add_argument("--mode", choices=("errorifexists", "overwrite", "append"),
                        default="errorifexists")
    parser.add_argument("--validate-counts", action="store_true")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("CMPT732-Flight-ETL").getOrCreate()
    try:
        raw = spark.read.option("header", True).csv(s3a_path(args.input))
        output = s3a_path(args.output)
        existing_rows = 0
        if args.validate_counts:
            input_counts = Observation("input_counts")
            raw = raw.observe(input_counts, F.count(F.lit(1)).alias("rows"))
            if args.mode == "append":
                jvm = spark.sparkContext._jvm
                path = jvm.org.apache.hadoop.fs.Path(output)
                if path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()).exists(path):
                    existing_rows = spark.read.parquet(output).count()
        clean = transform(raw)
        clean.write.mode(args.mode).partitionBy("year", "month").parquet(output)
        if args.validate_counts:
            expected = existing_rows + input_counts.get["rows"]
            actual = spark.read.parquet(output).count()
            if actual != expected:
                raise RuntimeError(f"Expected {expected} output rows, found {actual}")
            print(f"Verified {actual:,} output rows.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
