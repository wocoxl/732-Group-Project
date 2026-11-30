"""CMPT 732 | BTS flight-data cleaning pipeline.

Input: BTS On-Time Marketing Carrier CSV file(s), extracted from the ZIP.
Output: row-preserving Parquet dataset partitioned by year and month.

No flight filtering, deduplication, or row dropping is performed.
All source columns are kept (including BTS cancellation/diversion fields).
This is flight-data ETL, not the weather join or delay-prediction model.
"""

import argparse
import logging
from typing import List

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

LOG = logging.getLogger("flight_etl")

# Fields explicitly requested by the team. They must be present in each BTS CSV.
FLIGHT_INFO = [
    "FlightDate", "Operating_Airline", "Flight_Number_Marketing_Airline",
    "OriginCityName", "Origin", "Dest", "DestCityName", "Tail_Number",
]
TIME_FIELDS = [
    "CRSDepTime", "DepTime", "DepDelayMinutes",
    "CRSArrTime", "ArrTime", "ArrDelayMinutes",
]
DELAY_CAUSES = [
    "CarrierDelay", "WeatherDelay", "SecurityDelay",
    "LateAircraftDelay", "NASDelay",
]

# Additional original fields required to derive flags and time features.
SUPPORT_FIELDS = [
    "Year", "Month", "Cancelled", "Diverted", "DepDelay", "ArrDelay",
    "CRSElapsedTime",
]
REQUIRED_FIELDS = FLIGHT_INFO + TIME_FIELDS + DELAY_CAUSES + SUPPORT_FIELDS

# Convert all supported identifiers, measures and flags; leave other original
# BTS columns as strings rather than guessing their data types.
INTEGER_FIELDS = [
    "Year", "Quarter", "Month", "DayofMonth", "DayOfWeek",
    "Flight_Number_Marketing_Airline", "Flight_Number_Operating_Airline",
    "OriginAirportID", "DestAirportID", "OriginAirportSeqID",
    "DestAirportSeqID", "CRSDepTime", "DepTime", "CRSArrTime",
    "ArrTime", "DivAirportLandings", "DistanceGroup",
]
DOUBLE_FIELDS = [
    "DepDelay", "DepDelayMinutes", "ArrDelay", "ArrDelayMinutes",
    "CarrierDelay", "WeatherDelay", "SecurityDelay", "LateAircraftDelay",
    "NASDelay", "CRSElapsedTime", "ActualElapsedTime", "AirTime",
    "Distance", "TaxiOut", "TaxiIn", "DivArrDelay",
]
FLAG_FIELDS = ["Cancelled", "Diverted", "DepDel15", "ArrDel15"]


def quoted(column_name: str):
    """Safely reference an arbitrary input header, including embedded backticks."""
    return F.col("`" + column_name.replace("`", "``") + "`")


def standardize_headers(df: DataFrame) -> DataFrame:
    """Trim header whitespace; retain all columns, even extra raw columns.

    Spark may name an empty trailing BTS CSV header '_c119'.
    """
    new_names = [name.strip() for name in df.columns]
    if any(not name for name in new_names):
        # An actually blank header is renamed, not dropped.
        new_names = [name or f"unnamed_column_{i}" for i, name in enumerate(new_names)]
    if len(new_names) != len(set(new_names)):
        raise ValueError("Duplicate column names after trimming whitespace")
    return df.select(*[
        quoted(original).alias(clean)
        for original, clean in zip(df.columns, new_names)
    ])


def normalize_strings(df: DataFrame) -> DataFrame:
    """Trim cells and replace empty/NULL-like text with SQL NULL.
    No filtering is performed. The same number of rows is returned.
    """
    return df.select(*[
        F.when(
            (F.trim(quoted(name)) == "")
            | F.lower(F.trim(quoted(name))).isin("null", "none", "nan", "n/a"),
            F.lit(None).cast("string"),
        ).otherwise(F.trim(quoted(name))).alias(name)
        for name in df.columns
    ])

