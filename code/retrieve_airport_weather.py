"""Download IEM daily weather for airports in cleaned flight Parquet."""

import argparse
import csv
import io
import time
from collections import defaultdict
from datetime import date

import requests
from pyspark.sql import SparkSession, functions as F


DAILY_API = "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py"
AIRPORT_CODES = "https://davidmegginson.github.io/ourairports-data/airports.csv"
FIELDS = ("max_temp_f", "min_temp_f", "precip_in")
# BTS uses TT for multiple Pacific territories and lists DCA/IAD under DC.
AIRPORT_NETWORKS = {
    "DCA": "VA_ASOS", "IAD": "VA_ASOS", "GUM": "GU_ASOS",
    "SPN": "MP__ASOS", "PPG": "AS_ASOS",
}
STATION_ALIASES = {
    "AZA": "IWA", "BKG": "BBG", "CLD": "CRQ", "FCA": "GPI", "GUF": "JKA",
    "HHH": "HXD", "MQT": "SAW", "PBI": "DJT", "SCE": "UNV", "USA": "JQF",
}
WEATHER_SCHEMA = "date date, airport string, temperature_f double, precipitation_in double"


def airport_networks(flights, session):
    locations = flights.selectExpr("Origin as airport", "OriginCityName as city").unionByName(
        flights.selectExpr("Dest as airport", "DestCityName as city")
    ).select("airport", F.regexp_extract("city", r",\s*([A-Z]{2})$", 1).alias("state"))
    networks = defaultdict(dict)
    airport_states = {row.airport: row.state for row in locations.distinct().collect()}
    response = session.get(AIRPORT_CODES, timeout=(15, 90))
    response.raise_for_status()
    codes = {
        row["iata_code"]: row
        for row in csv.DictReader(io.StringIO(response.text))
        if row["iata_code"] in airport_states and row["type"] != "closed"
    }
    for airport, state in airport_states.items():
        metadata = codes.get(airport, {})
        region = metadata.get("iso_region", "")
        if region.startswith("US-"):
            state = region.removeprefix("US-")
        if state:
            network = AIRPORT_NETWORKS.get(airport, f"{state}_ASOS")
            networks[network][airport] = airport
            if airport in STATION_ALIASES:
                networks[network][STATION_ALIASES[airport]] = airport
            station = metadata.get("icao_code") or metadata.get("gps_code")
            if station and len(station) == 4:
                networks[network][station] = airport
    return networks, airport_states.keys()


def daily_rows(session, network, start, end):
    params = {
        "network": network,
        "sts": start.isoformat(), "ets": end.isoformat(),
        "format": "csv", "na": "blank", "var": ",".join(FIELDS),
    }
    for delay in (2, 5, 15, 30):
        # IEM requires sequential requests at least two seconds apart.
        time.sleep(delay)
        try:
            response = session.get(DAILY_API, params=params, timeout=(15, 90))
            response.raise_for_status()
        except (requests.ConnectionError, requests.Timeout):
            continue
        except requests.HTTPError as error:
            if error.response.status_code not in (429, 500, 502, 503, 504):
                raise
            continue
        rows = csv.DictReader(io.StringIO(response.text))
        if not {"station", "day", *FIELDS}.issubset(rows.fieldnames or ()):
            raise ValueError(f"Unexpected IEM response for {network} from {start} to {end}")
        return rows
    raise RuntimeError(f"IEM request failed for {network} from {start} to {end}")


def download_weather(session, networks, first_date, last_date):
    observations = {}
    for network, stations in sorted(networks.items()):
        for year in range(first_date.year, last_date.year + 1):
            start = max(first_date, date(year, 1, 1))
            end = min(last_date, date(year, 12, 31))
            for row in daily_rows(session, network, start, end):
                airport = stations.get(row["station"])
                if airport is None:
                    continue
                day = date.fromisoformat(row["day"])
                high, low, precip = (
                    float(row[field]) if row[field] else None for field in FIELDS
                )
                temperature = (high + low) / 2 if high is not None and low is not None else None
                key = (day, airport)
                if key not in observations or row["station"] == airport:
                    observations[key] = (day, airport, temperature, precip)
        print(f"Retrieved {network}", flush=True)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flights", required=True, help="Cleaned flight Parquet root")
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", required=True, help="Weather Parquet output directory")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be on or before --end")

    spark = SparkSession.builder.appName("Airport-Daily-Weather").getOrCreate()
    try:
        flights = spark.read.parquet(args.flights).filter(
            F.col("flight_date").between(args.start, args.end)
        )
        with requests.Session() as session:
            networks, expected = airport_networks(flights, session)
            observations = download_weather(session, networks, args.start, args.end)

        if not observations:
            raise ValueError("No airport weather observations matched the flight data")
        weather = spark.createDataFrame(
            list(observations.values()),
            WEATHER_SCHEMA,
        )
        weather.coalesce(2).write.parquet(args.output)
        spark.read.parquet(args.output).agg(
            F.count("*").alias("rows"),
            F.countDistinct("airport").alias("airports"),
            F.min("date").alias("first_date"),
            F.max("date").alias("last_date"),
            F.count("temperature_f").alias("temperature_values"),
            F.count("precipitation_in").alias("precipitation_values"),
        ).show(truncate=False)
        matched = {airport for _, airport in observations}
        print(f"Matched airports: {len(matched)}/{len(expected)}")
        print(f"Airports without matching IEM rows: {', '.join(sorted(expected - matched))}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
