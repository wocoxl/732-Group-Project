# CMPT 732 - Flight Data Cleaning (ETL)

## Overview

This project analyzes U.S. domestic flight delays using PySpark and AWS.

The flight data cleaning pipeline prepares raw flight data from the Bureau of Transportation Statistics (BTS) for three research questions:

1. **Delay Propagation:** Does a late arrival cause further delays on the same aircraft’s later flights? If so, can we predict the delay time on the later flights?
2. **Reliability:** Can we rank the reliability of airports, routes, or airlines based on delay information?
3. **Delay Factors:** Which factors are associated with the highest probability of a flight delay, and which are associated with the longest average delay? We will include flight origin and destination airport weather for this question. 

This module focuses on extracting, cleaning, transforming, and storing flight data for subsequent analysis and prediction.

## Dataset

**Source:** U.S. Bureau of Transportation Statistics (BTS)

**Dataset:** On-Time Marketing Carrier On-Time Performance

**Download:** https://transtats.bts.gov/PREZIP/

The dataset contains information about:

- Flight dates and aircraft information
- Airlines and airports
- Scheduled and actual departure/arrival times
- Departure and arrival delays
- Flight cancellations and diversions
- Reported delay causes

The current example dataset contains flight records from August 2026.

## Project Structure

    732-Group-Project/
    |
    |-- code/
    |   |-- clean_flights.py
    |
    |-- tests/
    |   |-- verify_etl.py
    |
    |-- data/
    |   |-- raw/
    |   |-- processed/
    |
    |-- README.md

The `data` directories are used for local storage and should not be committed to GitHub. The verification script can be included for data validation.

## Data Cleaning Pipeline

The ETL pipeline is implemented using PySpark DataFrames and consists of three main stages.

### 1. Extract

- Read raw BTS CSV files using PySpark.
- Support processing multiple monthly CSV datasets.
- Normalize column names by removing unnecessary whitespace.
- Check that required analysis columns exist.

### 2. Transform

#### Data Cleaning

- Preserve all original flight records.
- Preserve all original BTS data columns.
- Do not apply `filter()`, `dropna()`, or `dropDuplicates()` to remove records.
- Convert empty strings and recognized missing-value representations into NULL.
- Convert numeric fields to appropriate data types.
- Parse flight dates using DateType.
- Preserve cancelled and diverted flights.

#### Feature Engineering

Generate additional features for subsequent analysis:

- `flight_date`
- `year`
- `month`
- `route`
- `season`
- `day_of_week`
- `is_weekend`
- `is_cancelled`
- `is_diverted`
- `is_completed`
- `is_departure_delayed_15`
- `is_arrival_delayed_15`
- `scheduled_departure_hour`

The pipeline also creates local-clock departure time features. These are not UTC timestamps.

### 3. Load

Save cleaned data in Parquet format using Hive-style partitioning by year and month.

Example output:

    data/processed/flights/
    |
    |-- year=2026/
        |-- month=8/
            |-- part-00000-*.parquet
            |-- part-00001-*.parquet

Partitioning allows Spark to efficiently access selected years and months.

## Required Columns

The following columns are required for the project's three research questions.

### Flight Information

| Column | Description |
|--------|-------------|
| FlightDate | Date of flight |
| Operating_Airline | Operating airline |
| Flight_Number_Marketing_Airline | Marketing flight number |
| OriginCityName | Origin city |
| Origin | Origin airport |
| Dest | Destination airport |
| DestCityName | Destination city |
| Tail_Number | Aircraft identification number |

### Time Information

| Column | Description |
|--------|-------------|
| CRSDepTime | Scheduled departure time |
| DepTime | Actual departure time |
| DepDelayMinutes | Departure delay in minutes |
| CRSArrTime | Scheduled arrival time |
| ArrTime | Actual arrival time |
| ArrDelayMinutes | Arrival delay in minutes |

### Delay Information

| Column | Description |
|--------|-------------|
| CarrierDelay | Airline-related delay |
| WeatherDelay | Weather-related delay |
| SecurityDelay | Security-related delay |
| LateAircraftDelay | Delay caused by late-arriving aircraft |
| NASDelay | National Airspace System delay |

Other original BTS columns, including `DepDelay`, `ArrDelay`, `Cancelled`, `Diverted`, and `CRSElapsedTime`, are preserved for subsequent analysis.

## Requirements

- Python 3
- Apache Spark / PySpark
- Java
- AWS S3 access and compatible S3A configuration when using cloud storage

## Running the Pipeline

### Step 1: Prepare Input Data

Download the BTS flight dataset from:

https://transtats.bts.gov/PREZIP/

Extract the CSV files and place them in:

    data/raw/

### Step 2: Run Flight Cleaning

Run the following command from the project root directory:

    spark-submit code/clean_flights.py \
      --input 'data/raw/*.csv' \
      --output 'data/processed/flights' \
      --mode overwrite \
      --validate-counts

The pipeline will:

1. Read the original BTS flight data.
2. Clean and transform the dataset.
3. Preserve all original flight records.
4. Generate additional analysis features.
5. Save the cleaned dataset as partitioned Parquet files.

### Step 3: Validate Output

If `tests/verify_etl.py` is available, run:

    spark-submit tests/verify_etl.py \
      --raw 'data/raw/*.csv' \
      --output 'data/processed/flights'

The validation checks include:

- Required analysis columns are present.
- Original source columns are preserved.
- Input and output record counts match.
- Partition columns exist.
- The cleaned Parquet dataset can be read.

## AWS S3 Integration

The pipeline supports Amazon S3 storage when the Spark environment is properly configured.

Example:

    spark-submit code/clean_flights.py \
      --input 's3a://YOUR-BUCKET/raw/flights/*.csv' \
      --output 's3a://YOUR-BUCKET/processed/flights/' \
      --mode overwrite \
      --validate-counts

Amazon EMR can be used to execute the pipeline on larger datasets.

## Data Cleaning Notes

- All input flight records are preserved during transformation.
- Missing or invalid values may be represented as NULL.
- Cancelled and diverted flights are retained.
- Missing delay-cause values should not automatically be interpreted as zero.
- Original arrival and departure clock times are local to their respective airports.
- Cross-time-zone delay propagation analysis requires additional UTC conversion.
- Append mode does not automatically prevent duplicate records when input batches overlap.
- Records with missing partition dates may be written to Spark's default null partition directories.

## Downstream Analysis

### Question 1: Delay Propagation

**Research question:**

Does a late arrival cause further delays on the same aircraft’s later flights? If so, can we predict the delay time on the later flights?

Relevant columns include:

- `Tail_Number`
- `FlightDate`
- `Origin`
- `Dest`
- `CRSDepTime`
- `DepTime`
- `CRSArrTime`
- `ArrTime`
- `DepDelayMinutes`
- `ArrDelayMinutes`

The analysis will identify consecutive flights operated by the same aircraft using PySpark Window Functions.

Additional airport time-zone conversion is required before comparing flight times across different airports.

### Question 2: Reliability

**Research question:**

Can we rank the reliability of airports, routes, or airlines based on delay information?

Relevant columns include:

- `Operating_Airline`
- `Origin`
- `Dest`
- `route`
- `DepDelayMinutes`
- `ArrDelayMinutes`
- `Cancelled`
- `Diverted`

Potential reliability metrics include:

- Average arrival delay
- Average departure delay
- Percentage of flights delayed by at least 15 minutes
- Cancellation rate
- Route reliability

### Question 3: Delay Factors

**Research question:**

Which factors are associated with the highest probability of a flight delay, and which are associated with the longest average delay? 

Relevant columns include:

- `CarrierDelay`
- `WeatherDelay`
- `SecurityDelay`
- `LateAircraftDelay`
- `NASDelay`
- `Operating_Airline`
- `Origin`
- `Dest`
- `season`
- `scheduled_departure_hour`

Airport weather information will be obtained from the ASOS dataset:

https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py

Weather data will be processed separately and joined with the flight dataset using airport and time information.

## Current Status

The flight cleaning pipeline has been implemented.

Completed code components include:

- BTS CSV extraction
- Column normalization
- Missing-value handling
- Data type conversion
- Preservation of flight records
- Flight status indicators
- Delay-related features
- Route and date features
- Hive-style Parquet output
- Local and S3-compatible output paths

Python syntax and required input columns have been checked.

A complete end-to-end PySpark execution and Parquet output validation have not yet been confirmed.

## Next Steps

1. Run and validate the flight ETL pipeline using PySpark.
2. Store raw and cleaned datasets in Amazon S3.
3. Clean and integrate airport weather data.
4. Implement delay propagation analysis.
5. Develop airport, airline, and route reliability rankings.
6. Investigate flight delay factors.
7. Develop interactive visualizations and predictive models.
8. Complete the final project report, video demonstration, and AI usage report.

## Conclusion

The flight data cleaning pipeline provides a reusable foundation for the CMPT 732 group project.

By preserving original flight records and columns, generating analysis features, and storing results in partitioned Parquet format, the pipeline supports scalable analysis of flight delays using PySpark and AWS.


