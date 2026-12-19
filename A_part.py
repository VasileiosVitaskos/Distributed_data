import time
from math import sqrt
import os

from pyspark.sql import SparkSession
import pyspark.sql.functions as F

spark = SparkSession.builder \
    .appName("AllPairsMatching_UltraFast") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

CORES = spark.sparkContext.defaultParallelism
NUM_REDUCERS = CORES * 2
spark.conf.set("spark.sql.shuffle.partitions", str(NUM_REDUCERS))
spark.conf.set("spark.sql.adaptive.enabled", "true")


N = int(os.getenv("N", "10000"))

disease_names = [
    "Covid-19", "Pneumonia",
    "Lung carcinoma", "Multiple sclerosis", "cystic fibrosis"
]

disease_array_col = F.array(*[F.lit(name) for name in disease_names])
num_diseases = len(disease_names)

df = spark.range(N) \
    .withColumn(
        "disease_base",
        F.element_at(disease_array_col, F.ceil(F.rand() * num_diseases).cast("int"))
    ) \
    .withColumn(
        "disease",
        F.concat(F.col("disease_base"), F.lit("_"), F.col("id").cast("string"))
    ) \
    .withColumn(
        "patients",
        F.round(F.rand() * (5000 - 10) + 10).cast("int")
    ) \
    .select("id", "disease", "patients")

df.cache()
print(f"Data generated successfully: {df.count()} rows")


def naive_all_pairs_df(df):
    return df.alias("a").join(df.alias("b"), F.col("a.id") < F.col("b.id")) \
             .selectExpr(
                 "a.disease as disease_A",
                 "b.disease as disease_B",
                 "abs(a.patients - b.patients) as patients_diff"
             )

def compute_num_groups(n, num_reducers):
    return max(2, int(sqrt(n / num_reducers)))

def group_based_all_pairs_df(df, num_reducers):
    n = df.count()
    g = compute_num_groups(n, num_reducers)

    df_g = df.withColumn("gid", F.abs(F.hash(F.col("disease"))) % g)

    left = df_g.withColumn("p_i", F.col("gid")) \
               .withColumn("p_j", F.explode(F.expr(f"sequence(gid, {g-1})"))) \
               .alias("a")

    right = df_g.withColumn("p_j", F.col("gid")) \
                .withColumn("p_i", F.explode(F.expr("sequence(0, gid)"))) \
                .alias("b")

    left_rep = left.repartition(num_reducers, "p_i", "p_j")
    right_rep = right.repartition(num_reducers, "p_i", "p_j")

    joined = left_rep.join(right_rep, ["p_i", "p_j"])

    # only the diagonal cells (i, i) see a pair twice, and a record paired with itself
    valid_pairs = joined.filter(
        (F.col("a.gid") < F.col("b.gid")) |
        ((F.col("a.gid") == F.col("b.gid")) & (F.col("a.id") < F.col("b.id")))
    )

    return valid_pairs.selectExpr(
        "a.disease as disease_A",
        "b.disease as disease_B",
        "abs(a.patients - b.patients) as patients_diff"
    )

def sql_all_pairs(spark, df):
    df.createOrReplaceTempView("diseases_table")
    return spark.sql("""
        SELECT
            a.disease                    AS disease_A,
            b.disease                    AS disease_B,
            ABS(a.patients - b.patients) AS patients_diff
        FROM diseases_table a
        JOIN diseases_table b
          ON a.id < b.id
    """)


print("Running SQL approach...")
t0 = time.time()
sql_result = sql_all_pairs(spark, df)
sql_count  = sql_result.count()
sql_time   = time.time() - t0

print("Running naive approach...")
t0 = time.time()
naive_result = naive_all_pairs_df(df)
naive_count  = naive_result.count()
naive_time   = time.time() - t0

print("Running group-based approach...")
t0 = time.time()
group_result = group_based_all_pairs_df(df, NUM_REDUCERS)
group_count  = group_result.count()
group_time   = time.time() - t0

print("\nSQL Query Plan (Spark Catalyst):")
sql_result.explain(extended=False)

n = N
g = compute_num_groups(n, NUM_REDUCERS)
reducers_naive = n * (n - 1) // 2
reducers_group = g * (g - 1) // 2 + g

print("\n" + "="*55)
print(f"  n={n} | r={NUM_REDUCERS} | g=√({n}/{NUM_REDUCERS})={g}")
print(f"  {'':20} {'Pairs':>8} {'Time':>8} {'Reducers':>10}")
print("-"*55)
print(f"  {'Naive':<20} {naive_count:>8} {naive_time:>7.2f}s {reducers_naive:>10}")
print(f"  {'Group-based':<20} {group_count:>8} {group_time:>7.2f}s {reducers_group:>10}")
print(f"  {'SQL':<20} {sql_count:>8} {sql_time:>7.2f}s {'auto':>10}")
print("="*55)

spark.stop()

html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>PySpark Execution Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background-color:
        h2 {{ color:
        table {{ border-collapse: collapse; width: 100%; max-width: 800px; background:
        th, td {{ padding: 12px 15px; text-align: left; border-bottom: 1px solid
        th {{ background-color:
        tr:hover {{ background-color:
        .metrics {{ margin-bottom: 20px; font-weight: bold; color:
    </style>
</head>
<body>
    <h2>PySpark All-Pairs Matching Results</h2>
    <div class="metrics">
        Dataset Size (N): {n:,} <br>
        Reducers (r): {NUM_REDUCERS} <br>
        Buckets (g): {g}
    </div>
    <table>
        <tr>
            <th>Approach</th>
            <th>Pairs Generated</th>
            <th>Execution Time (s)</th>
            <th>Target Reducers</th>
        </tr>
        <tr>
            <td>Naive</td>
            <td>{naive_count:,}</td>
            <td>{naive_time:.2f}</td>
            <td>{reducers_naive:,}</td>
        </tr>
        <tr>
            <td>Group-based</td>
            <td>{group_count:,}</td>
            <td>{group_time:.2f}</td>
            <td>{reducers_group:,}</td>
        </tr>
        <tr>
            <td>SQL (Catalyst)</td>
            <td>{sql_count:,}</td>
            <td>{sql_time:.2f}</td>
            <td>Auto</td>
        </tr>
    </table>
</body>
</html>
"""

with open("/out/report_A.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("\nHTML report saved to /out/report_A.html")
