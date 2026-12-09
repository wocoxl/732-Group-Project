import argparse
from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression

GAP_EDGES = [0.5, 1, 1.5, 2, 3, 5]   # 计划间隔（小时）分 7 档：<0.5, 0.5-1, ..., 3-5, >=5
N_GAP = len(GAP_EDGES) + 1
CAP = 600                            # 前一班延误超过 600 分钟按 600 算，避免极端值主导
TOP_AIRPORTS = 50                    # 航班最多的 50 个机场单独建模，其余合并成 OTHER
CAUSES = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']


def bucket(c, edges, labels):
    # 和 Q3 一样的分档；缺失值归入 'missing'
    expr = functions.lit(labels[-1])
    for e, l in reversed(list(zip(edges, labels))):
        expr = functions.when(c <= e, l).otherwise(expr)
    return functions.when(c.isNotNull(), expr).otherwise('missing')


def add_weather(df, weather, side):
    w = weather.select(functions.col('date').cast('date').alias('FlightDate'),
                       functions.col('airport').alias(side),
                       functions.col('temperature_f').alias('t'),
                       functions.col('precipitation_in').alias('p'))
    t, p = functions.col('t'), functions.col('p')
    return (df.join(functions.broadcast(w), ['FlightDate', side], 'left')
            .withColumn(side + '_precip', bucket(p, [0, 0.1, 0.5, 1], ['0 none', '1 (0,0.1]', '2 (0.1,0.5]', '3 (0.5,1]', '4 >1']))
            .withColumn(side + '_temp', bucket(t, [20, 32, 50, 80], ['0 <=20F', '1 20-32', '2 32-50', '3 50-80', '4 >80F']))
            .withColumn(side + '_snow', functions.when(t.isNull() | p.isNull(), 'missing')
                        .when((p > 0) & (t <= 32), 'snow_likely').otherwise('no_snow'))
            .drop('t', 'p'))


def gap_cat():
    expr = functions.lit(N_GAP - 1)
    for i, e in reversed(list(enumerate(GAP_EDGES))):
        expr = functions.when(functions.col('gap') < e, i).otherwise(expr)
    return expr


def prepare(pairs, weather, target):
    df = pairs.filter((functions.col('Diverted') == 0) & functions.col(target).isNotNull())
    df = add_weather(df, weather, 'Origin')
    if target == 'arr_delay_next':
        df = add_weather(df, weather, 'Dest')
    x = functions.least(functions.col('arr_delay'), functions.lit(CAP))
    df = (df.withColumn('label', functions.col(target))
            .withColumn('gap_cat', gap_cat())
            # 前一班延误 减去 计划间隔，正数部分就是“吃掉缓冲后还剩的延误”
            .withColumn('excess', functions.greatest(x - functions.col('gap') * 60, functions.lit(0.0))))
    # 每个间隔档单独一个斜率（相当于把 Q1 的 table2 放进回归里）
    for k in range(N_GAP):
        df = df.withColumn('arr_delay_g%d' % k, functions.when(functions.col('gap_cat') == k, x).otherwise(0.0))
    for c in ['dep_hour', 'month', 'day_of_week', 'gap_cat']:
        df = df.withColumn(c + '_s', functions.col(c).cast('string'))
    return df


def evaluate(df, pred, name, subset):
    err = functions.col('label') - functions.col(pred)
    r = (df.filter(functions.col(pred).isNotNull())
         .agg(functions.count('*').alias('n'),
              functions.avg(functions.abs(err)).alias('mae'),
              functions.sqrt(functions.avg(err ** 2)).alias('rmse'),
              (1 - functions.avg(err ** 2) / functions.var_pop('label')).alias('r2'))
         .first())
    return (name, subset, r['n'], r['mae'], r['rmse'], r['r2'])


def write_csv(df, path):
    df.coalesce(1).write.csv(path, header=True, mode='overwrite')


def main(args):
    pairs = spark.read.parquet(args.pairs)
    weather = spark.read.parquet(args.weather)
    df = prepare(pairs, weather, args.target)

    # 1. 按时间切：最后 12 个月做测试
    max_date = df.agg(functions.max('FlightDate')).first()[0]
    is_test = functions.col('FlightDate') > functions.add_months(functions.lit(max_date), -12)
    train, test = df.filter(~is_test), df.filter(is_test)
    if args.drop_2021h1:
        train = train.filter(~((functions.col('year') == 2021) & (functions.col('month') <= 6)))
    if args.sample < 1:
        train = train.sample(fraction=args.sample, seed=732)

    top = [r['Origin'] for r in train.groupBy('Origin').count()
           .orderBy(functions.desc('count')).limit(TOP_AIRPORTS).collect()]
    origin_top = functions.when(functions.col('Origin').isin(top), functions.col('Origin')).otherwise('OTHER')
    train = train.withColumn('origin_top', origin_top)
    test = test.withColumn('origin_top', origin_top)

    # 2. 特征
    cats = ['airline', 'origin_top', 'dep_hour_s', 'month_s', 'day_of_week_s', 'gap_cat_s',
            'Origin_precip', 'Origin_temp', 'Origin_snow']
    if args.target == 'arr_delay_next':
        cats += ['Dest_precip', 'Dest_temp', 'Dest_snow']
    nums = ['excess'] + ['arr_delay_g%d' % k for k in range(N_GAP)]
    idx = [c + '_idx' for c in cats]
    ohe = [c + '_ohe' for c in cats]
    featurizer = Pipeline(stages=[
        StringIndexer(inputCols=cats, outputCols=idx, handleInvalid='keep', stringOrderType='frequencyDesc'),
        OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid='keep'),
        VectorAssembler(inputCols=nums + ohe, outputCol='features'),
    ]).fit(train)
    train_f = featurizer.transform(train).persist(StorageLevel.MEMORY_AND_DISK)
    test_f = featurizer.transform(test)

    # 3. 线性回归（normal 求解器会给出标准误和 p 值）
    model = LinearRegression(featuresCol='features', labelCol='label', solver='normal', regParam=0.0).fit(train_f)

    attrs = train_f.schema['features'].metadata['ml_attr']['attrs']
    names = [a['name'] for a in sorted([a for g in attrs.values() for a in g], key=lambda a: a['idx'])]
    s = model.summary
    try:
        se, tv, pv = s.coefficientStandardErrors, s.tValues, s.pValues
    except Exception:   # 矩阵奇异时 Spark 会改用迭代求解，拿不到 p 值
        se = tv = pv = [None] * (len(names) + 1)
    coefs = [(n, float(c), se[i], tv[i], pv[i]) for i, (n, c) in enumerate(zip(names, model.coefficients))]
    coefs.append(('intercept', float(model.intercept), se[-1], tv[-1], pv[-1]))
    write_csv(spark.createDataFrame(coefs, 'feature string, coef double, std_err double, t double, p double'),
              args.output + '/coefficients')
    print('train r2 =', s.r2, ' n =', s.numInstances)

    # 4. 基线：训练集均值；Q1 做法（每个 gap_bin 一条直线）
    train_mean = train.agg(functions.avg('label')).first()[0]
    q1 = (train.groupBy('gap_bin')
          .agg((functions.covar_samp('arr_delay', 'label') / functions.var_samp('arr_delay')).alias('b'),
               functions.avg('arr_delay').alias('mx'), functions.avg('label').alias('my')))
    pred = (model.transform(test_f)
            .join(functions.broadcast(q1), 'gap_bin', 'left')
            .withColumn('pred_mean', functions.lit(train_mean))
            .withColumn('pred_q1', functions.coalesce(
                functions.col('my') + functions.col('b') * (functions.col('arr_delay') - functions.col('mx')),
                functions.lit(train_mean))))

    # Q3 的 p×f：只适用于到达延误，且只能评估“已经知道延误原因”的航班
    has_pf = args.target == 'arr_delay_next' and args.q3_global
    if has_pf:
        g = spark.read.csv(args.q3_global, header=True, inferSchema=True).first()
        has = lambda c: functions.col(c) > 0
        num = sum(functions.when(has(c), functions.lit(g['p_' + c] * g['f_' + c])).otherwise(0.0) for c in CAUSES)
        den = sum(functions.when(has(c), functions.lit(g['p_' + c])).otherwise(0.0) for c in CAUSES)
        total = sum(functions.coalesce(functions.col(c), functions.lit(0.0)) for c in CAUSES)
        valid = (functions.col('label') >= 15) & (functions.abs(total - functions.col('label')) <= 1)
        pred = pred.withColumn('pred_pf', functions.when(valid & (den > 0), num / den)) \
                   .withColumn('valid', valid)
    pred = pred.persist(StorageLevel.MEMORY_AND_DISK)

    # 5. 评估
    rows = [evaluate(pred, 'prediction', 'regression', 'all'),
            evaluate(pred, 'pred_mean', 'train_mean', 'all'),
            evaluate(pred, 'pred_q1', 'q1_per_gap_bin', 'all')]
    if has_pf:
        sub = pred.filter(functions.col('pred_pf').isNotNull())
        rows += [evaluate(sub, 'prediction', 'regression', 'delayed_with_causes'),
                 evaluate(sub, 'pred_pf', 'q3_p_times_f', 'delayed_with_causes')]
    metrics = spark.createDataFrame(rows, 'model string, subset string, n long, mae double, rmse double, r2 double')
    write_csv(metrics, args.output + '/metrics')
    metrics.show(truncate=False)

    # 按间隔档看误差（看传播在多长间隔后消失）
    by_gap = (pred.groupBy('gap_cat')
              .agg(functions.count('*').alias('n'),
                   functions.avg('label').alias('actual_mean'),
                   functions.avg('prediction').alias('pred_mean'),
                   functions.avg(functions.abs(functions.col('label') - functions.col('prediction'))).alias('mae_regression'),
                   functions.avg(functions.abs(functions.col('label') - functions.col('pred_q1'))).alias('mae_q1'))
              .orderBy('gap_cat'))
    write_csv(by_gap, args.output + '/metrics_by_gap')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pairs', required=True, help='Q1 输出的 pairs parquet')
    parser.add_argument('--weather', required=True, help='机场天气 parquet')
    parser.add_argument('--output', required=True)
    parser.add_argument('--target', choices=['dep_delay', 'arr_delay_next'], default='dep_delay')
    parser.add_argument('--q3-global', help='Q3 的 global 输出目录，target=arr_delay_next 时用来算 p×f 基线')
    parser.add_argument('--drop-2021h1', action='store_true', help='训练集去掉 2021 年 1-6 月')
    parser.add_argument('--sample', type=float, default=1.0, help='训练集抽样比例')
    args = parser.parse_args()

    spark = SparkSession.builder.appName('delay regression').getOrCreate()
    assert spark.version >= '3.0'
    spark.sparkContext.setLogLevel('WARN')
    main(args)