import sys
assert sys.version_info >= (3, 5)
from pyspark.sql import SparkSession, functions
from pyspark.sql.window import Window

LATE = 15           # 前一班到达延误 > 15 分钟才算迟到
MAX_GAP_HOUR = 12   # 只看 12 小时以内的间隔
MIN_N = 100         # 每档至少多少对才计算斜率
THRESHOLD = 0.1     # delay_factor 低于这个值算“基本不传导”


def to_min(c):
    return functions.floor(functions.col(c) / 100) * 60 + functions.col(c) % 100


def main(inputs, output):
    df = spark.read.parquet(inputs)
    df = df.toDF(*[c.strip() for c in df.columns])
    df = df.select(
        'Tail_Number', 'Origin', 'Dest',
        functions.regexp_replace(functions.col('FlightDate').cast('string'), '/', '-').cast('date').alias('FlightDate'),
        functions.col('CRSDepTime').cast('int').alias('CRSDepTime'),
        functions.col('CRSArrTime').cast('int').alias('CRSArrTime'),
        functions.col('DepDelayMinutes').cast('double').alias('DepDelayMinutes'),
        functions.col('ArrDelayMinutes').cast('double').alias('ArrDelayMinutes'),
        functions.col('Cancelled').cast('double').alias('Cancelled'))

    flights = (df.filter((functions.col('Cancelled') == 0) & functions.col('Tail_Number').isNotNull())
               .select('Tail_Number', 'FlightDate', 'Origin', 'Dest',
                       to_min('CRSDepTime').alias('dep_min'),
                       to_min('CRSArrTime').alias('arr_min'),
                       'DepDelayMinutes', 'ArrDelayMinutes'))

    w = Window.partitionBy('Tail_Number').orderBy('FlightDate', 'dep_min')

    days = functions.datediff(functions.col('FlightDate'), functions.col('prev_date'))   # 0 = 同一天，1 = 第二天
    dep_t = days * 1440 + functions.col('dep_min')                                      # 第二天起飞：1440 + 分钟
    prev_arr_t = (functions.col('prev_arr_min')
                  + functions.when(functions.col('prev_arr_min') < functions.col('prev_dep_min'), 1440)
                  .otherwise(0))                                             # 跨午夜到达：1440 + 分钟

    pairs = (flights
             .withColumn('prev_date', functions.lag('FlightDate').over(w))
             .withColumn('prev_dest', functions.lag('Dest').over(w))
             .withColumn('prev_dep_min', functions.lag('dep_min').over(w))
             .withColumn('prev_arr_min', functions.lag('arr_min').over(w))
             .withColumn('arr_delay', functions.lag('ArrDelayMinutes').over(w))
             .filter(functions.col('prev_dest') == functions.col('Origin'))
             .withColumn('gap', (dep_t - prev_arr_t) / 60)
             .filter((functions.col('gap') >= 0) & (functions.col('gap') < MAX_GAP_HOUR)
                     & (functions.col('arr_delay') >= LATE))
             .select((functions.floor(functions.col('gap') * 2) / 2).alias('gap_bin'),
                     'arr_delay',
                     functions.col('DepDelayMinutes').alias('dep_delay'))
             .cache())

    table1 = (pairs.groupBy('gap_bin',
                            (functions.floor(functions.col('arr_delay') / 5) * 5).alias('arr_delay_bin'))
              .agg(functions.count('*').alias('n'),
                   functions.avg('dep_delay').alias('avg_dep_delay'))
              .orderBy('gap_bin', 'arr_delay_bin'))
    table1.write.csv(output + '/table1', header=True, mode='overwrite')

    table2 = (pairs.groupBy('gap_bin')
              .agg(functions.count('*').alias('n'),
                   (functions.covar_samp('arr_delay', 'dep_delay')
                    / functions.var_samp('arr_delay')).alias('delay_factor'),
                   functions.corr('arr_delay', 'dep_delay').alias('r'),
                   functions.avg('arr_delay').alias('mean_x'),
                   functions.avg('dep_delay').alias('mean_y'))
              .filter(functions.col('n') >= MIN_N)
              .withColumn('intercept',
                          functions.col('mean_y') - functions.col('delay_factor') * functions.col('mean_x'))
              .withColumn('r2', functions.col('r') ** 2)
              .select('gap_bin', 'n', 'delay_factor', 'intercept', 'r2')
              .orderBy('gap_bin')
              .cache())
    table2.write.csv(output + '/table2', header=True, mode='overwrite')

    x = (table2.filter(functions.col('delay_factor') < THRESHOLD)
    .agg(functions.min('gap_bin')).first()[0])
    print('x =', x, 'hours')


if __name__ == '__main__':
    inputs = sys.argv[1]
    output = sys.argv[2]
    spark = SparkSession.builder.appName('q1 delay propagation').getOrCreate()
    assert spark.version >= '3.0'
    spark.sparkContext.setLogLevel('WARN')
    main(inputs, output)