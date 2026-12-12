import argparse
import math
from statistics import mean
from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, OneHotEncoder, SQLTransformer, VectorAssembler
from pyspark.ml.regression import LinearRegression

from result_tables import read_result

GAP_EDGES = [0.5, 1, 1.5, 2, 3, 5]   # 计划间隔（小时）分 7 档：<0.5, 0.5-1, ..., 3-5, >=5
N_GAP = len(GAP_EDGES) + 1
CAP = 600                            # 前一班延误超过 600 分钟按 600 算，避免极端值主导
TOP_AIRPORTS = 50                    # 航班最多的 50 个机场单独建模，其余合并成 OTHER
CAUSES = ['CarrierDelay', 'WeatherDelay', 'NASDelay', 'SecurityDelay', 'LateAircraftDelay']
VALIDATION_YEARS = (2021, 2022, 2023, 2024)
TEST_YEAR = 2025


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
    return functions.when(functions.col('gap').isNotNull(), expr)


def prepare(flights, weather, target, use_pairs=True):
    df = flights.filter((functions.col('Diverted') == 0) & functions.col(target).isNotNull())
    df = add_weather(df, weather, 'Origin')
    if target == 'arr_delay_next':
        df = add_weather(df, weather, 'Dest')
    df = df.withColumn('label', functions.col(target))
    for c in ('dep_hour', 'month', 'day_of_week'):
        df = df.withColumn(c + '_s', functions.col(c).cast('string'))
    if not use_pairs:
        return df

    x = functions.least(functions.col('arr_delay'), functions.lit(CAP))
    df = (df.withColumn('gap_cat', gap_cat())
            # 前一班延误 减去 计划间隔，正数部分就是“吃掉缓冲后还剩的延误”
            .withColumn('excess', functions.greatest(x - functions.col('gap') * 60, functions.lit(0.0))))
    # 每个间隔档单独一个斜率（相当于把 Q1 的 table2 放进回归里）
    for k in range(N_GAP):
        df = df.withColumn('arr_delay_g%d' % k, functions.when(functions.col('gap_cat') == k, x).otherwise(0.0))
    return df.withColumn('gap_cat_s', functions.col('gap_cat').cast('string'))


def evaluate_predictions(df, comparisons):
    aggregates = []
    for index, (prediction, _, _, subset_filter) in enumerate(comparisons):
        include = functions.col(prediction).isNotNull()
        if subset_filter is not None:
            include = include & subset_filter
        label = functions.col('label')
        error = functions.when(include, label - functions.col(prediction))
        mse = functions.avg(error ** 2)
        variance = functions.var_pop(functions.when(include, label))
        aggregates.append(functions.struct(
            functions.count(functions.when(include, 1)).alias('n'),
            functions.avg(functions.abs(error)).alias('mae'),
            functions.sqrt(mse).alias('rmse'),
            (1 - functions.try_divide(mse, variance)).alias('r2'),
        ).alias(f'metrics_{index}'))
    metrics = df.agg(*aggregates).first()
    return [
        (name, subset, *metrics[index])
        for index, (_, name, subset, _) in enumerate(comparisons)
    ]


def write_csv(df, path):
    df.coalesce(1).write.csv(path, header=True, mode='overwrite')


def training_rows(train, args):
    if args.drop_2021h1:
        train = train.filter(~((functions.col('year') == 2021) & (functions.col('month') <= 6)))
    if args.sample < 1:
        train = train.sample(fraction=args.sample, seed=732)
    return train


def fit_featurizer(train, target, use_pairs):
    top = [r['Origin'] for r in train.groupBy('Origin').count()
           .orderBy(functions.desc('count'), 'Origin').limit(TOP_AIRPORTS).collect()]
    airports = ', '.join(f"CAST(unhex('{airport.encode().hex()}') AS STRING)" for airport in top if airport is not None)
    condition = f'Origin IN ({airports})' if airports else 'FALSE'
    origin_feature = SQLTransformer(
        statement=f"SELECT *, CASE WHEN {condition} THEN Origin ELSE 'OTHER' END AS origin_top FROM __THIS__"
    )

    # 2. 特征
    cats = ['airline', 'origin_top', 'dep_hour_s', 'month_s', 'day_of_week_s',
            'Origin_precip', 'Origin_temp', 'Origin_snow']
    if use_pairs:
        cats.insert(5, 'gap_cat_s')
    if target == 'arr_delay_next':
        cats += ['Dest_precip', 'Dest_temp', 'Dest_snow']
    nums = ['excess'] + ['arr_delay_g%d' % k for k in range(N_GAP)] if use_pairs else []
    idx = [c + '_idx' for c in cats]
    ohe = [c + '_ohe' for c in cats]
    featurizer = Pipeline(stages=[
        origin_feature,
        StringIndexer(inputCols=cats, outputCols=idx, handleInvalid='keep', stringOrderType='frequencyDesc'),
        OneHotEncoder(inputCols=idx, outputCols=ohe, handleInvalid='keep'),
        VectorAssembler(inputCols=nums + ohe, outputCol='features'),
    ]).fit(train)
    return featurizer


def fit_regression(train, reg_param):
    return LinearRegression(
        featuresCol='features', labelCol='label', solver='normal', regParam=reg_param
    ).fit(train)


def with_baselines(train, evaluation, use_pairs):
    train_mean = train.agg(functions.avg('label')).first()[0]
    evaluation = evaluation.withColumn('pred_mean', functions.lit(train_mean))
    if not use_pairs:
        return evaluation
    per_gap = train.groupBy('gap_bin').agg(
        functions.expr('try_divide(covar_samp(arr_delay, label), var_samp(arr_delay))').alias('b'),
        functions.avg('arr_delay').alias('mx'), functions.avg('label').alias('my'),
    )
    return (evaluation.join(functions.broadcast(per_gap), 'gap_bin', 'left')
            .withColumn('pred_q1', functions.coalesce(
                functions.col('my') + functions.col('b') * (functions.col('arr_delay') - functions.col('mx')),
                functions.lit(train_mean))))


def select_regularization(development, args, use_pairs):
    rows = []
    baseline_comparisons = [('pred_mean', 'train_mean', 'all', None)]
    if use_pairs:
        baseline_comparisons.insert(0, ('pred_q1', 'q1_per_gap_bin', 'all', None))
    for year in VALIDATION_YEARS:
        print(f'Validating on {year}', flush=True)
        fold_train = training_rows(development.filter(functions.col('cv_year') != year), args)
        validation = development.filter(functions.col('cv_year') == year)
        baselines = with_baselines(fold_train, validation, use_pairs)
        featurizer = fit_featurizer(fold_train, args.target, use_pairs)
        train_f = featurizer.transform(fold_train).select('features', 'label').persist(StorageLevel.MEMORY_AND_DISK)
        validation_f = featurizer.transform(baselines).select(
            'features', 'label', *(comparison[0] for comparison in baseline_comparisons)
        ).persist(
            StorageLevel.MEMORY_AND_DISK
        )
        try:
            baseline_metrics = evaluate_predictions(validation_f, baseline_comparisons)
            rows.extend((year, None, *metrics) for metrics in baseline_metrics)
            for reg_param in args.reg_params:
                prediction = fit_regression(train_f, reg_param).transform(validation_f)
                metrics, = evaluate_predictions(prediction, [('prediction', 'regression', 'all', None)])
                rows.append((year, reg_param, *metrics))
        finally:
            train_f.unpersist()
            validation_f.unpersist()

    scores = {
        reg_param: mean(row[5] for row in rows if row[1] == reg_param)
        for reg_param in args.reg_params
    }
    selected = min(scores, key=lambda reg_param: (scores[reg_param], -reg_param))
    session = development.sparkSession
    write_csv(session.createDataFrame(
        rows, 'validation_year int, reg_param double, model string, subset string, n long, '
        'mae double, rmse double, r2 double',
    ).orderBy('validation_year', 'model', 'reg_param'), args.output + '/validation_folds')
    summaries = [(param, mae, param == selected) for param, mae in scores.items()]
    write_csv(session.createDataFrame(
        summaries, 'reg_param double, mean_validation_mae double, selected boolean',
    ).orderBy('mean_validation_mae', functions.desc('reg_param')), args.output + '/validation_summary')
    print(f'Selected regParam={selected} with mean validation MAE={scores[selected]:.4f}', flush=True)
    return selected


def run_regression(flights, weather, args, use_pairs):
    df = prepare(flights, weather, args.target, use_pairs).withColumn(
        'cv_year', functions.year('FlightDate')
    )
    # Share the weather joins and row-level features without taking heap from model fitting.
    development = df.filter(functions.col('cv_year').isin(*VALIDATION_YEARS)).persist(
        StorageLevel.DISK_ONLY
    )
    test = df.filter(functions.col('cv_year') == TEST_YEAR)
    try:
        # This first action also materializes the development data for the folds.
        observed = {row.cv_year for row in development.select('cv_year').distinct().collect()}
        if not test.isEmpty():
            observed.add(TEST_YEAR)
        missing = set((*VALIDATION_YEARS, TEST_YEAR)) - observed
        if missing:
            raise ValueError(f'Missing eligible observations for years: {sorted(missing)}')
        train_and_evaluate(development, test, weather, args, use_pairs)
    finally:
        development.unpersist()


def train_and_evaluate(development, test, weather, args, use_pairs):
    spark = development.sparkSession
    reg_param = select_regularization(development, args, use_pairs)
    train = training_rows(development, args)
    featurizer = fit_featurizer(train, args.target, use_pairs)
    train_f = featurizer.transform(train).select('features', 'label').persist(StorageLevel.MEMORY_AND_DISK)
    test_f = featurizer.transform(test)

    # 3. 线性回归（normal 求解器会给出标准误和 p 值）
    model = fit_regression(train_f, reg_param)
    fitted = PipelineModel(stages=[*featurizer.stages, model])
    fitted.write().overwrite().save(args.output + '/best_model')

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
    train_f.unpersist()

    # 4. 基线：训练集均值；Q1 做法（每个 gap_bin 一条直线）
    pred = with_baselines(train, model.transform(test_f), use_pairs)

    # Q3 的 p×f：只适用于到达延误，且只能评估“已经知道延误原因”的航班
    has_pf = args.target == 'arr_delay_next' and args.q3_global
    if has_pf:
        g = read_result(spark, args.q3_global).first()
        has = lambda c: functions.col(c) > 0
        num = sum(functions.when(has(c), functions.lit(g['p_' + c] * g['f_' + c])).otherwise(0.0) for c in CAUSES)
        den = sum(functions.when(has(c), functions.lit(g['p_' + c])).otherwise(0.0) for c in CAUSES)
        total = sum(functions.coalesce(functions.col(c), functions.lit(0.0)) for c in CAUSES)
        valid = (functions.col('label') >= 15) & (functions.abs(total - functions.col('label')) <= 1)
        pred = pred.withColumn('pred_pf', functions.when(valid & (den > 0), num / den)) \
                   .withColumn('valid', valid)
    pred = pred.persist(StorageLevel.MEMORY_AND_DISK)

    # 5. 评估
    comparisons = [
        ('prediction', 'regression', 'all', None),
        ('pred_mean', 'train_mean', 'all', None),
    ]
    if use_pairs:
        comparisons.append(('pred_q1', 'q1_per_gap_bin', 'all', None))
    if has_pf:
        delayed = functions.col('pred_pf').isNotNull()
        comparisons += [
            ('prediction', 'regression', 'delayed_with_causes', delayed),
            ('pred_pf', 'q3_p_times_f', 'delayed_with_causes', delayed),
        ]
    rows = evaluate_predictions(pred, comparisons)
    metrics = spark.createDataFrame(rows, 'model string, subset string, n long, mae double, rmse double, r2 double')
    write_csv(metrics, args.output + '/metrics')
    metrics.show(truncate=False)

    group = 'gap_cat' if use_pairs else 'dep_hour'
    baseline = 'pred_q1' if use_pairs else 'pred_mean'
    baseline_error = 'mae_q1' if use_pairs else 'mae_train_mean'
    grouped = (pred.groupBy(group)
              .agg(functions.count('*').alias('n'),
                   functions.avg('label').alias('actual_mean'),
                   functions.avg('prediction').alias('pred_mean'),
                   functions.avg(functions.abs(functions.col('label') - functions.col('prediction'))).alias('mae_regression'),
                   functions.avg(functions.abs(functions.col('label') - functions.col(baseline))).alias(baseline_error))
              .orderBy(group))
    write_csv(grouped, args.output + ('/metrics_by_gap' if use_pairs else '/metrics_by_hour'))
    pred.unpersist()

    if args.comparison_pairs:
        paired_test = spark.read.parquet(args.comparison_pairs).filter(functions.year('FlightDate') == TEST_YEAR)
        paired_test = prepare(paired_test, weather, args.target, use_pairs)
        shared_rows = evaluate_predictions(fitted.transform(paired_test), [
            ('prediction', 'regression', 'paired_2025', None),
        ])
        write_csv(spark.createDataFrame(shared_rows, metrics.schema), args.output + '/metrics_paired_subset')


def add_training_arguments(parser):
    parser.add_argument('--weather', required=True, help='机场天气 parquet')
    parser.add_argument('--output', required=True)
    parser.add_argument('--target', choices=['dep_delay', 'arr_delay_next'], default='dep_delay')
    parser.add_argument('--q3-global', help='Optional Q3 baseline Parquet or legacy CSV, built from 2021–2024 only')
    parser.add_argument('--drop-2021h1', action='store_true', help='训练集去掉 2021 年 1-6 月')
    parser.add_argument('--sample', type=float, default=1.0, help='训练集抽样比例')
    parser.add_argument('--reg-params', type=float, nargs='+', default=[0.0, 0.1, 1.0],
                        help='L2 regularization strengths to compare by mean validation MAE')


def validate_training_arguments(parser, args):
    if not 0 < args.sample <= 1:
        parser.error('--sample must be in (0, 1]')
    if any(not math.isfinite(value) or value < 0 for value in args.reg_params):
        parser.error('--reg-params values must be finite and nonnegative')
    args.reg_params = sorted(set(args.reg_params))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--pairs', help='Delay propagation pairs Parquet')
    inputs.add_argument('--flights', help='Curated flight Parquet (see delay_regression_all_flights.py)')
    parser.add_argument('--comparison-pairs', help='Optional pairs Parquet for 2025 comparison only')
    add_training_arguments(parser)
    args = parser.parse_args()
    if args.comparison_pairs and not args.flights:
        parser.error('--comparison-pairs requires --flights')
    validate_training_arguments(parser, args)

    spark = SparkSession.builder.appName('delay regression').getOrCreate()
    spark.sparkContext.setLogLevel('WARN')
    try:
        if args.flights:
            from delay_regression_all_flights import flight_inputs
            flights = flight_inputs(spark.read.parquet(args.flights))
        else:
            flights = spark.read.parquet(args.pairs)
        run_regression(flights, spark.read.parquet(args.weather), args, bool(args.pairs))
    finally:
        spark.stop()
