import sys
assert sys.version_info >= (3, 5)
from pyspark.sql import SparkSession, functions
from pyspark.sql.window import Window

LATE = 15           # 前一班到达延误 >= 15 分钟才算迟到
MAX_GAP_HOUR = 12   # 只看 12 小时以内的间隔
MIN_N = 100         # 每组至少多少对才计算斜率
THRESHOLD = 0.1     # delay_factor 低于这个值算“基本不传导”
SHORT_GAP = 2       # 航司/机场汇总只看 2 小时以内的衔接
CAUSES = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']
DOUBLES = ['DepDelayMinutes', 'ArrDelayMinutes', 'DepDelay', 'Cancelled', 'Diverted'] + CAUSES


def to_min(c):
    return functions.floor(functions.col(c) / 100) * 60 + functions.col(c) % 100


def factor(df, keys):
    return (df.groupBy(*keys)
            .agg(functions.count('*').alias('n'),
                 (functions.covar_samp('arr_delay', 'dep_delay') / functions.var_samp('arr_delay')).alias('delay_factor'),
                 functions.corr('arr_delay', 'dep_delay').alias('r'),
                 functions.avg('arr_delay').alias('mean_x'),
                 functions.avg('dep_delay').alias('mean_y'))
            .filter(functions.col('n') >= MIN_N)
            .withColumn('intercept', functions.col('mean_y') - functions.col('delay_factor') * functions.col('mean_x'))
            .withColumn('r2', functions.col('r') ** 2))


def build_pairs(df, retain_unmatched=False):
    df = df.toDF(*[c.strip() for c in df.columns])
    flights = (df.select(
                   'Tail_Number', 'Origin', 'Dest',
                   functions.col('Operating_Airline').alias('airline'),
                   functions.regexp_replace(functions.col('FlightDate').cast('string'), '/', '-').cast('date').alias('FlightDate'),
                   to_min('CRSDepTime').alias('dep_min'),
                   to_min('CRSArrTime').alias('arr_min'),
                   *[functions.col(c).cast('double').alias(c) for c in DOUBLES])
               .filter(functions.col('Cancelled') == 0))

    tail = functions.col('Tail_Number')
    aircraft_keys = [tail]
    if retain_unmatched:
        # An unknown tail must never be linked to another flight with an unknown tail.
        aircraft_keys.append(functions.when(tail.isNull(), functions.monotonically_increasing_id()))
    else:
        flights = flights.filter(tail.isNotNull())
    w = Window.partitionBy(*aircraft_keys).orderBy('FlightDate', 'dep_min')
    days = functions.datediff(functions.col('FlightDate'), functions.col('prev_date'))       # 0 = 同一天，1 = 第二天
    dep_t = days * 1440 + functions.col('dep_min')
    prev_arr_t = (functions.col('prev_arr_min')
                  + functions.when(functions.col('prev_arr_min') < functions.col('prev_dep_min'), 1440).otherwise(0))  

    linked = (flights
            .withColumn('prev_date', functions.lag('FlightDate').over(w))
            .withColumn('prev_dest', functions.lag('Dest').over(w))
            .withColumn('prev_dep_min', functions.lag('dep_min').over(w))
            .withColumn('prev_arr_min', functions.lag('arr_min').over(w))
            .withColumn('arr_delay', functions.lag('ArrDelayMinutes').over(w))
            .withColumn('gap', (dep_t - prev_arr_t) / 60))
    valid_gap = (
        (functions.col('prev_dest') == functions.col('Origin'))
        & (functions.col('gap') >= 0)
        & (functions.col('gap') < MAX_GAP_HOUR)
    )
    if retain_unmatched:
        linked = linked.withColumns({
            'gap': functions.when(valid_gap, functions.col('gap')),
            'arr_delay': functions.coalesce(
                functions.when(valid_gap, functions.col('arr_delay')), functions.lit(0.0)
            ),
        })
    else:
        linked = linked.filter(valid_gap & functions.col('arr_delay').isNotNull())
    return linked.select('Tail_Number', 'FlightDate',
                    functions.year('FlightDate').alias('year'),
                    functions.month('FlightDate').alias('month'),
                    functions.dayofweek('FlightDate').alias('day_of_week'),
                    'airline', 'Origin', 'Dest',
                    (functions.floor(functions.col('dep_min') / 60) % 24).cast('int').alias('dep_hour'),
                    'gap',
                    (functions.floor(functions.col('gap') * 2) / 2).alias('gap_bin'),
                    'arr_delay',                                                  # 前一班到达延误
                    functions.col('DepDelayMinutes').alias('dep_delay'),          # 这一班起飞延误
                    functions.col('DepDelay').alias('dep_delay_signed'),
                    functions.col('ArrDelayMinutes').alias('arr_delay_next'),     # 这一班到达延误
                    'Diverted', *CAUSES)                                          # 原因列只用于基线，不能当特征


def write_csv(df, path):
    df.coalesce(1).write.csv(path, header=True, mode='overwrite')


def main(inputs, output):
    build_pairs(spark.read.parquet(inputs)) \
        .write.partitionBy('year').parquet(output + '/pairs', mode='overwrite')
    pairs = spark.read.parquet(output + '/pairs')
    late = pairs.filter(functions.col('arr_delay') >= LATE).cache()

    table1 = (late.groupBy('gap_bin', (functions.floor(functions.col('arr_delay') / 5) * 5).alias('arr_delay_bin'))
              .agg(functions.count('*').alias('n'), functions.avg('dep_delay').alias('avg_dep_delay'))
              .orderBy('gap_bin', 'arr_delay_bin'))
    write_csv(table1, output + '/table1')

    table2 = (factor(late, ['gap_bin'])
              .select('gap_bin', 'n', 'delay_factor', 'intercept', 'r2')
              .orderBy('gap_bin').cache())
    write_csv(table2, output + '/table2')

    x = table2.filter(functions.col('delay_factor') < THRESHOLD).agg(functions.min('gap_bin')).first()[0]
    print('x =', x, 'hours')

    for key, name in [('airline', 'airline'), ('Origin', 'airport')]:
        by_gap = (factor(late, [key, 'gap_bin'])
                  .select(key, 'gap_bin', 'n', 'delay_factor', 'intercept', 'r2')
                  .orderBy(key, 'gap_bin'))
        write_csv(by_gap, output + '/by_' + name + '_gap')

        short = (factor(late.filter(functions.col('gap') < SHORT_GAP), [key])
                 .select(key,
                         functions.col('n').alias('n_short'),
                         functions.col('delay_factor').alias('delay_factor_short'),
                         functions.col('r2').alias('r2_short')))
        turn = pairs.groupBy(key).agg(
            functions.count('*').alias('n_pairs'),
            functions.expr('percentile_approx(gap, 0.5)').alias('median_gap'),
            functions.avg((functions.col('gap') < 1).cast('int')).alias('share_gap_lt_1h'),
            functions.avg((functions.col('arr_delay') >= LATE).cast('int')).alias('share_late_inbound'))
        summary = (turn.join(short, key, 'left')
                   .withColumn('eligible', functions.coalesce(functions.col('n_short') >= MIN_N, functions.lit(False)))
                   .orderBy(functions.desc_nulls_last('delay_factor_short')))
        summary.write.parquet(output + '/by_' + name, mode='overwrite')


if __name__ == '__main__':
    inputs = sys.argv[1]
    output = sys.argv[2]
    spark = SparkSession.builder.appName('q1 delay propagation').getOrCreate()
    assert spark.version >= '3.0'
    spark.sparkContext.setLogLevel('WARN')
    main(inputs, output)
