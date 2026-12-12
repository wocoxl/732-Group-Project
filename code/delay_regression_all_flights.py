"""Train delay regressions on all eligible flights, with optional incoming-delay imputation."""

import argparse

from pyspark.sql import SparkSession, functions as F

from delay_propagation import build_pairs, to_min
from delay_regression import (
    CAUSES, add_training_arguments, run_regression, validate_training_arguments,
)


def flight_inputs(flights):
    return flights.filter(F.col('Cancelled') == 0).select(
        F.col('flight_date').alias('FlightDate'),
        'year', 'month', 'day_of_week', 'Origin', 'Dest', 'Diverted', *CAUSES,
        F.col('Operating_Airline').alias('airline'),
        (F.floor(to_min('CRSDepTime') / 60) % 24).cast('int').alias('dep_hour'),
        F.col('DepDelayMinutes').alias('dep_delay'),
        F.col('ArrDelayMinutes').alias('arr_delay_next'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flights', required=True, help='Curated flight Parquet')
    parser.add_argument('--incoming-delay', choices=['omit', 'zero'], default='omit',
                        help='Omit incoming features or keep them and fill missing delay with zero')
    parser.add_argument('--comparison-pairs', help='Optional pairs Parquet for 2025 comparison only')
    add_training_arguments(parser)
    args = parser.parse_args()
    validate_training_arguments(parser, args)

    spark = SparkSession.builder.appName('delay regression on individual flights').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    try:
        raw = spark.read.parquet(args.flights)
        use_incoming = args.incoming_delay == 'zero'
        flights = build_pairs(raw, retain_unmatched=True) if use_incoming else flight_inputs(raw)
        run_regression(flights, spark.read.parquet(args.weather), args, use_incoming)
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
