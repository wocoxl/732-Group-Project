"""Read reusable Spark results, including older CSV exports."""


def read_result(spark, path, fmt="auto"):
    if fmt == "auto":
        context = spark.sparkContext
        location = context._jvm.org.apache.hadoop.fs.Path(path)
        fs = location.getFileSystem(context._jsc.hadoopConfiguration())
        status = fs.getFileStatus(location)
        entries = fs.listStatus(location) if status.isDirectory() else [status]
        suffixes = {
            entry.getPath().getName().rsplit(".", 1)[-1].lower()
            for entry in entries
            if entry.isFile() and not entry.getPath().getName().startswith(("_", "."))
        }
        fmt = next((kind for kind in ("parquet", "csv") if kind in suffixes), None)
        if fmt is None:
            raise ValueError(f"No Parquet or CSV result files found at {path}")
        reader = spark.read.option("pathGlobFilter", f"*.{fmt}")
    else:
        reader = spark.read

    if fmt == "csv":
        return reader.csv(path, header=True, inferSchema=True)
    return reader.parquet(path)
