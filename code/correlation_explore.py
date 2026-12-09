import argparse
import math
import numpy as np
import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions

MIN_FLIGHTS = 1000   # 全组统一门槛
MAX_UNKNOWN = 0.01   # Q2 结果未知的航班占比上限
MIN_WET = 100        # 大雨天航班少于这个数，不算天气敏感度
HEAVY_RAIN = 0.5     # 日降水 > 0.5 英寸算大雨天

Q1_COLS = ['delay_factor_short', 'median_gap', 'share_gap_lt_1h', 'share_late_inbound']
Q2_COLS = ['on_time_pct', 'cancellation_pct', 'diversion_pct']
Q3_COLS = ['P_delay', 'exp_if_delayed', 'p_CarrierDelay', 'p_WeatherDelay', 'p_NASDelay', 'p_LateAircraftDelay']
W_COLS = ['mean_temp', 'heavy_rain_share', 'snow_share', 'weather_sensitivity']
SOURCE = {**{c: 'Q1' for c in Q1_COLS}, **{c: 'Q2' for c in Q2_COLS},
          **{c: 'Q3' for c in Q3_COLS}, **{c: 'Weather' for c in W_COLS}}
# 定义上几乎是同一个量，相关性必然很高，不能当发现
MECHANICAL = {frozenset(['on_time_pct', 'P_delay'])}

# 层级: (Q1 文件, Q1 键, Q2 表, Q3 文件, Q3 键)
LEVELS = {
    'airline': ('by_airline', 'airline', 'airline', 'by_airline', 'airline'),
    'airport': ('by_airport', 'Origin', 'airport', 'by_Origin', 'Origin'),
    'route':   (None, None, 'route', 'by_route', 'route'),
}


def read_csv(path):
    return spark.read.csv(path, header=True, inferSchema=True)


def q1_table(q1_dir, name, key):
    return (read_csv(q1_dir + '/' + name)
            .filter(functions.col('eligible').cast('boolean'))
            .select(functions.col(key).alias('key'), *Q1_COLS))


def q2_table(q2_dir, name, fmt):
    """把 Q2 的月度 count 加总成全期，再重新算比例"""
    counts = ['flight_count', 'on_time_count', 'cancelled_count', 'diverted_count', 'unknown_outcome_count']
    df = (spark.read.format(fmt).option('header', True).option('inferSchema', True)
          .load(q2_dir + '/monthly/' + name)
          .groupBy('entity_id')
          .agg(*[functions.sum(functions.col(c).cast('long')).alias(c) for c in counts]))
    for pct, c in [('on_time_pct', 'on_time_count'), ('cancellation_pct', 'cancelled_count'),
                   ('diversion_pct', 'diverted_count')]:
        df = df.withColumn(pct, 100.0 * functions.col(c) / functions.col('flight_count'))
    return (df.filter((functions.col('flight_count') >= MIN_FLIGHTS)
                      & (functions.col('unknown_outcome_count') <= MAX_UNKNOWN * functions.col('flight_count')))
            .select(functions.col('entity_id').alias('key'), *Q2_COLS))


def q3_table(q3_dir, name, key):
    return (read_csv(q3_dir + '/' + name)
            .filter(functions.col('n_flights') >= MIN_FLIGHTS)
            .select(functions.col(key).alias('key'),
                    functions.log(functions.col('n_flights')).alias('log_n'), *Q3_COLS))


def weather_flights(flights_path, weather_path):
    """每个航班配上出发机场当天的天气"""
    w = spark.read.parquet(weather_path).select(
        functions.col('date').cast('date').alias('date'),
        functions.col('airport').alias('Origin'),
        functions.col('temperature_f').alias('t'),
        functions.col('precipitation_in').alias('p'))
    return (spark.read.parquet(flights_path)
            .filter((functions.col('Cancelled') == 0) & functions.col('DepDelayMinutes').isNotNull())
            .select(functions.col('flight_date').cast('date').alias('date'), 'Origin',
                    functions.col('Operating_Airline').alias('airline'),
                    functions.concat_ws('-', 'Origin', 'Dest').alias('route'),
                    (functions.col('DepDelayMinutes') >= 15).cast('int').alias('late'))
            .join(functions.broadcast(w), ['date', 'Origin'], 'left')
            .persist(StorageLevel.MEMORY_AND_DISK))


def weather_table(f, key):
    """天气暴露（按航班加权）和天气敏感度（大雨天 vs 无雨天的起飞延误率差）"""
    p, t, late = functions.col('p'), functions.col('t'), functions.col('late')
    wet, dry = p > HEAVY_RAIN, p == 0
    return (f.groupBy(key)
            .agg(functions.avg(t).alias('mean_temp'),
                 functions.avg(wet.cast('int')).alias('heavy_rain_share'),
                 functions.avg(((p > 0) & (t <= 32)).cast('int')).alias('snow_share'),
                 functions.count(functions.when(wet, 1)).alias('n_wet'),
                 functions.avg(functions.when(wet, late)).alias('p_late_wet'),
                 functions.avg(functions.when(dry, late)).alias('p_late_dry'))
            .withColumn('weather_sensitivity',
                        functions.when(functions.col('n_wet') >= MIN_WET,
                                       functions.col('p_late_wet') - functions.col('p_late_dry')))
            .select(functions.col(key).alias('key'), *W_COLS))


def pval(r, df):
    """Fisher z 近似的双侧 p 值"""
    if df <= 0 or abs(r) >= 1 or np.isnan(r):
        return float('nan')
    return math.erfc(abs(math.atanh(r)) * math.sqrt(df) / math.sqrt(2))


def bh(p):
    """Benjamini-Hochberg 校正，控制多重比较"""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def resid(y, x):
    slope, intercept = np.polyfit(x, y, 1)
    return y - (slope * x + intercept)


def cross_pairs(pdf, cols):
    """只算跨来源的变量对：Spearman + 控制航班量的偏相关"""
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if SOURCE[a] == SOURCE[b]:
                continue
            d = pdf[[a, b, 'log_n']].dropna().rank()
            n = len(d)
            if n < 8:
                continue
            r = np.corrcoef(d[a], d[b])[0, 1]
            pr = np.corrcoef(resid(d[a], d['log_n']), resid(d[b], d['log_n']))[0, 1]
            rows.append({'var1': a, 'src1': SOURCE[a], 'var2': b, 'src2': SOURCE[b], 'n': n,
                         'spearman': r, 'p': pval(r, n - 3),
                         'partial': pr, 'p_partial': pval(pr, n - 4),
                         'mechanical': frozenset([a, b]) in MECHANICAL})
    out = pd.DataFrame(rows)
    out['q_partial'] = bh(out['p_partial'].fillna(1))
    return out.sort_values('partial', key=lambda s: -s.abs())


def write_pandas(pandas_df, path):
    spark.createDataFrame(pandas_df).coalesce(1).write.csv(path, header=True, mode='overwrite')


def main(args):
    flights = weather_flights(args.flights, args.weather)
    for level, (q1_name, q1_key, q2_name, q3_name, q3_key) in LEVELS.items():
        df = (q3_table(args.q3, q3_name, q3_key)
              .join(q2_table(args.q2, q2_name, args.q2_format), 'key')
              .join(weather_table(flights, level if level != 'airport' else 'Origin'), 'key', 'left'))
        cols = Q2_COLS + Q3_COLS + W_COLS
        if q1_name:
            df = df.join(q1_table(args.q1, q1_name, q1_key), 'key', 'left')
            cols = Q1_COLS + cols
        pdf = df.toPandas()
        print(level, 'entities:', len(pdf))

        # 合并后的宽表（画散点图用）
        write_pandas(pdf, args.output + '/' + level + '/merged')

        # 全部变量的 Spearman 矩阵
        matrix = pdf[cols + ['log_n']].corr(method='spearman').reset_index().rename(columns={'index': 'variable'})
        write_pandas(matrix, args.output + '/' + level + '/spearman_matrix')

        # 跨来源的变量对，按偏相关绝对值排序
        pairs = cross_pairs(pdf, cols)
        write_pandas(pairs.astype({'mechanical': bool}), args.output + '/' + level + '/cross_pairs')
        print(pairs[~pairs['mechanical']].head(10).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--q1', required=True, help='Q1 输出目录')
    parser.add_argument('--q2', required=True, help='Q2 输出根目录（--output 那个）')
    parser.add_argument('--q3', required=True, help='Q3 输出目录')
    parser.add_argument('--flights', required=True, help='curated 航班 parquet')
    parser.add_argument('--weather', required=True, help='retrieve_airport_weather.py 输出的天气 parquet')
    parser.add_argument('--output', required=True)
    parser.add_argument('--q2-format', choices=['parquet', 'csv'], default='parquet')
    args = parser.parse_args()

    spark = SparkSession.builder.appName('correlation between results').getOrCreate()
    assert spark.version >= '3.0'
    spark.sparkContext.setLogLevel('WARN')
    main(args)