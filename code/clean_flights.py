"""CMPT 732 flight ETL: read raw BTS CSV files, clean them, and save Parquet.
"""

import argparse

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.utils import AnalysisException

from clean_flights import (
    DOUBLE_FIELDS, FLAG_FIELDS, INTEGER_FIELDS, REQUIRED_FIELDS,
    normalize_strings, quoted, standardize_headers,
)

def s3a_path(path):
    # Open-source Spark reads S3 through "s3a://". EMR accepts both forms.
    if path.startswith("s3://"):
        return "s3a://" + path[len("s3://"):]
    return path


def try_cast(column_name, data_type):
    return F.expr(f"try_cast(`{column_name}` AS {data_type})")


def clock_to_minutes(column_name):
    clock = F.col(column_name)
    hours = F.floor(clock / 100)
    minutes = clock % 100
    valid = clock.between(0, 2359) & minutes.between(0, 59)
    return F.when(valid, hours * 60 + minutes).when(clock == 2400, 1440)


def local_timestamp(date_column, minutes_column):
    one_minute = F.expr("INTERVAL 1 MINUTE")
    return date_column.cast("timestamp_ntz") + minutes_column.cast("long") * one_minute


def add_minutes(timestamp_column, minutes_column):
    one_minute = F.expr("INTERVAL 1 MINUTE")
    return timestamp_column + minutes_column * one_minute

# Cleaning
# ---------------------------------------------------------------------------

def transform(raw):
    # tidy the header
    raw = standardize_headers(raw)

    empty_columns = [c for c in raw.columns if c.startswith("_c") and c[2:].isdigit()]
    raw = raw.drop(*empty_columns)

    missing = sorted(set(REQUIRED_FIELDS) - set(raw.columns))
    if missing:
        raise ValueError("Missing BTS columns: " + ", ".join(missing))

    # clean the values.
    df = normalize_strings(raw)

    # give each column the right type
    new_columns = []
    for name in df.columns:
        if name in INTEGER_FIELDS:
            column = try_cast(name, "int")
        elif name in DOUBLE_FIELDS or name in FLAG_FIELDS:
            column = try_cast(name, "double")
        else:
            column = quoted(name)
        if name == "Year":
            column = column.alias("bts_year")
        elif name == "Month":
            column = column.alias("bts_month")
        else:
            column = column.alias(name)
        new_columns.append(column)
    df = df.select(*new_columns)

    # date features
    df = df.withColumn("flight_date", try_cast("FlightDate", "date"))
    day = F.col("flight_date")
    month = F.month(day)
    df = df.withColumn("year", F.coalesce(F.year(day), F.col("bts_year")))
    df = df.withColumn("month", F.coalesce(month, F.col("bts_month")))
    df = df.withColumn("route", F.concat("Origin", F.lit("-"), "Dest"))
    df = df.withColumn("season",
                       F.when(month.isin(12, 1, 2), "winter")
                        .when(month.isin(3, 4, 5), "spring")
                        .when(month.isin(6, 7, 8), "summer")
                        .when(month.isin(9, 10, 11), "fall"))
    df = df.withColumn("day_of_week", F.dayofweek(day))
    df = df.withColumn("is_weekend", F.col("day_of_week").isin(1, 7))

    # flight outcome flags
    cancelled = F.col("Cancelled") == 1
    diverted = F.col("Diverted") == 1
    completed = (F.col("Cancelled") == 0) & (F.col("Diverted") == 0)
    df = df.withColumn("is_cancelled", cancelled)
    df = df.withColumn("is_diverted", diverted)
    df = df.withColumn("is_completed", completed)
    # "Delayed" = 15+ minutes late (the BTS / FAA definition).
    # NULL for flights that did not complete, because they have no delay
    df = df.withColumn("is_departure_delayed_15", F.when(completed, F.col("DepDelayMinutes") >= 15))
    df = df.withColumn("is_arrival_delayed_15", F.when(completed, F.col("ArrDelayMinutes") >= 15))

    # scheduled departure time 
    departure_minutes = clock_to_minutes("CRSDepTime")
    scheduled_departure = local_timestamp(day, departure_minutes)

    # scheduled arrival time (DESTINATION airport's local clock)
    arrival_minutes = clock_to_minutes("CRSArrTime")
    flight_minutes = F.coalesce(F.col("CRSElapsedTime"), F.lit(0))
    days_later = F.round((departure_minutes + flight_minutes - arrival_minutes) / 1440).cast("int")
    arrival_date = F.date_add(day, days_later)
    scheduled_arrival = local_timestamp(arrival_date, arrival_minutes)

    # hour() of the timestamp is always 0-23 (a 2400 departure becomes hour 0)
    df = df.withColumn("scheduled_departure_hour", F.hour(scheduled_departure))
    df = df.withColumn("scheduled_departure_ts", scheduled_departure)
    df = df.withColumn("scheduled_arrival_ts", scheduled_arrival)

    # actual times = scheduled time + delay
    df = df.withColumn("actual_departure_local_ts",
                       add_minutes(scheduled_departure, try_cast("DepDelay", "long")))
    df = df.withColumn("actual_arrival_local_ts",
                       add_minutes(scheduled_arrival, try_cast("ArrDelay", "long")))
    return df



def main(input_path, output_path, mode, validate_counts):
    raw = spark.read.option("header", True).csv(input_path)

    # Transform
    clean = transform(raw)

    if validate_counts:
        expected = raw.count()
        if mode == "append":
            # In append mode the output also contains the rows already there.
            try:
                expected += spark.read.parquet(output_path).count()
            except AnalysisException:
                pass  # output folder does not exist yet

    # Load
    clean.write.mode(mode).partitionBy("year", "month").parquet(output_path)

    # Check that no row was lost or duplicated
    if validate_counts:
        actual = spark.read.parquet(output_path).count()
        if actual != expected:
            raise RuntimeError(f"Expected {expected} output rows, found {actual}")
        print(f"Verified {actual:,} output rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="BTS CSV file, folder or glob (local or s3://)")
    parser.add_argument("--output", required=True, help="Parquet output folder (local or s3://)")
    parser.add_argument("--mode", choices=("errorifexists", "overwrite", "append"),
                        default="errorifexists")
    parser.add_argument("--validate-counts", action="store_true",
                        help="check that the output has the same number of rows as the input")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("CMPT732-Flight-ETL").getOrCreate()
    assert spark.version >= "3.2"  # try_cast() needs Spark 3.2+
    spark.sparkContext.setLogLevel("WARN")
    try:
        main(s3a_path(args.input), s3a_path(args.output), args.mode, args.validate_counts)
    finally:
        spark.stop()
