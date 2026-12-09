import sys
from functools import reduce
from operator import add
from pyspark.sql import SparkSession, functions as F

CAUSES = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']
MIN_FLIGHTS = 1000  # 组内航班数达到此值才 eligible（参与排名）
MIN_CAUSE = 30      # 某原因出现次数不足时用全局 f 兜底


def bucket(c, edges, labels):
    # c <= edges[i] 归入 labels[i]，都不满足归入最后一个
    expr = F.lit(labels[-1])
    for e, l in reversed(list(zip(edges, labels))):
        expr = F.when(c <= e, l).otherwise(expr)
    return F.when(c.isNotNull(), expr)


def prepare(flights, weather):
    df = flights.filter((F.col('Cancelled').cast('double') == 0) & F.col('ArrDelayMinutes').isNotNull()).select(
        F.regexp_replace(F.col('FlightDate').cast('string'), '/', '-').cast('date').alias('date'),
        F.col('Operating_Airline').alias('airline'), 'Origin', 'Dest',
        F.col('ArrDelayMinutes').cast('double').alias('delay'),
        *[F.col(c).cast('double').alias(c) for c in CAUSES])

    total = reduce(add, [F.col(c) for c in CAUSES])
    df = df.withColumn('delayed', (F.col('delay') >= 15).cast('int')) \
           .withColumn('valid', F.coalesce((F.col('delay') >= 15) & (F.abs(total - F.col('delay')) <= 1), F.lit(False)).cast('int')) \
           .withColumn('route', F.concat_ws('-', 'Origin', 'Dest'))

    w = weather.select(F.col('date').cast('date'), 'airport',
                       F.col('temperature_f').alias('t'), F.col('precipitation_in').alias('p'))
    for side in ['Origin', 'Dest']:
        ws = w.select('date', F.col('airport').alias(side),
                      F.col('t').alias(side + '_t'), F.col('p').alias(side + '_p'))
        df = df.join(F.broadcast(ws), ['date', side], 'left')
        t, p = F.col(side + '_t'), F.col(side + '_p')
        df = df.withColumn(side + '_precip', bucket(p, [0, 0.1, 0.5, 1], ['0 none', '1 (0,0.1]', '2 (0.1,0.5]', '3 (0.5,1]', '4 >1'])) \
               .withColumn(side + '_temp', bucket(t, [20, 32, 50, 80], ['0 <=20F', '1 20-32', '2 32-50', '3 50-80', '4 >80F'])) \
               .withColumn(side + '_snow', F.when(t.isNotNull() & p.isNotNull(),
                                                  F.when((p > 0) & (t <= 32), 'snow_likely').otherwise('no_snow')))
    return df


def metrics(df, key, g=None):
    v = F.col('valid') == 1
    aggs = [F.count('*').alias('n_flights'), F.avg('delayed').alias('P_delay'),
            F.sum(F.when(v, F.col('delay'))).alias('total_min')]
    for c in CAUSES:
        has = v & (F.col(c) > 0)
        aggs += [F.sum(F.when(v, F.col(c))).alias('min_' + c),
                 F.count(F.when(has, 1)).alias('cnt_' + c),
                 F.avg(F.when(has, F.col('delay'))).alias('f_' + c)] 
    out = df.filter(F.col(key).isNotNull()).groupBy(key).agg(*aggs)
    for c in CAUSES:
        out = out.withColumn('p_' + c, F.col('min_' + c) / F.col('total_min'))
        if g:
            out = out.withColumn('f_' + c, F.when(F.col('cnt_' + c) >= MIN_CAUSE, F.col('f_' + c))
                                            .otherwise(F.lit(g['f_' + c])))
    exp = reduce(add, [F.coalesce(F.col('p_' + c) * F.col('f_' + c), F.lit(0.0)) for c in CAUSES])
    return out.withColumn('exp_if_delayed', exp) \
              .withColumn('exp_per_flight', F.col('P_delay') * exp) \
              .withColumn('eligible', F.col('n_flights') >= MIN_FLIGHTS) \
              .drop('total_min', *['min_' + c for c in CAUSES])


def validate(df, g):
    # 每个延误航班按其原因组合，用全局 p、f 加权预测，再和实际比较
    has = lambda c: F.col(c) > 0
    num = reduce(add, [F.when(has(c), F.lit((g['p_' + c] or 0) * (g['f_' + c] or 0))).otherwise(0.0) for c in CAUSES])
    den = reduce(add, [F.when(has(c), F.lit(g['p_' + c] or 0)).otherwise(0.0) for c in CAUSES])
    v = df.filter('valid = 1') \
          .withColumn('pattern', F.concat_ws('+', *[F.when(has(c), F.lit(c)) for c in CAUSES])) \
          .withColumn('pred', num / den)
    combos = v.groupBy('pattern').agg(F.count('*').alias('n'), F.avg('delay').alias('actual_mean'),
                                      F.first('pred').alias('pred')).orderBy(F.desc('n'))
    mean = v.agg(F.avg('delay')).first()[0]
    stats = v.agg(F.avg(F.abs(F.col('delay') - F.col('pred'))).alias('mae'),
                  (1 - F.sum((F.col('delay') - F.col('pred')) ** 2) / F.sum((F.col('delay') - mean) ** 2)).alias('r2'))
    return combos, stats


def write(df, path):
    df.coalesce(1).write.csv(path, header=True, mode='overwrite')


def main(flights_path, weather_path, output):
    df = prepare(spark.read.parquet(flights_path), spark.read.parquet(weather_path)).cache()

    glob = metrics(df.withColumn('scope', F.lit('ALL')), 'scope')
    g = glob.first().asDict()
    glob.write.parquet(output + '/global', mode='overwrite')

    for key in ['airline', 'Origin', 'route', 'Origin_precip', 'Origin_temp', 'Origin_snow',
                'Dest_precip', 'Dest_temp', 'Dest_snow']:
        table = metrics(df, key, g).orderBy(F.desc('P_delay'))
        path = output + '/by_' + key
        if key in ('airline', 'Origin', 'route'):
            table.write.parquet(path, mode='overwrite')
        else:
            write(table, path)

    combos, stats = validate(df, g)
    write(combos, output + '/combinations')
    write(stats, output + '/validation')


if __name__ == '__main__':
    spark = SparkSession.builder.appName('q3 delay factors').getOrCreate()
    assert spark.version >= '3.0'
    spark.sparkContext.setLogLevel('WARN')
    main(sys.argv[1], sys.argv[2], sys.argv[3])
