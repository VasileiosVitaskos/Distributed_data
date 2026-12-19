import time
import math
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
import os

spark = SparkSession.builder \
    .appName("TriadicJoin_MultiWay") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

CORES = spark.sparkContext.defaultParallelism
NUM_REDUCERS = CORES * 2
spark.conf.set("spark.sql.shuffle.partitions", str(NUM_REDUCERS))

N = int(os.getenv("N", "100000"))
print(f"Creating tables A, B, C with {N:,} rows each")

df_A = spark.range(N) \
    .select(F.col("id").alias("x"), (F.rand() * 100000).cast("int").alias("y"))

df_B = spark.range(N) \
    .select((F.rand() * 100000).cast("int").alias("y"), (F.rand() * 100000).cast("int").alias("z"))

df_C = spark.range(N) \
    .select((F.rand() * 100000).cast("int").alias("z"), (F.rand() * 100000).cast("int").alias("w"))

df_A.cache()
df_B.cache()
df_C.cache()
df_A.count()
df_B.count()
df_C.count()

def direct_3way_join(A, B, C, reducers):
    s_y = max(1, int(math.sqrt(reducers)))
    s_z = reducers // s_y
    actual_reducers = s_y * s_z

    A_mapped = A.withColumn("h_y", F.col("y") % s_y) \
                .withColumn("h_z", F.explode(F.expr(f"sequence(0, {s_z - 1})")))

    C_mapped = C.withColumn("h_z", F.col("z") % s_z) \
                .withColumn("h_y", F.explode(F.expr(f"sequence(0, {s_y - 1})")))

    B_mapped = B.withColumn("h_y", F.col("y") % s_y) \
                .withColumn("h_z", F.col("z") % s_z)

    A_rep = A_mapped.repartition(actual_reducers, "h_y", "h_z")
    B_rep = B_mapped.repartition(actual_reducers, "h_y", "h_z")
    C_rep = C_mapped.repartition(actual_reducers, "h_y", "h_z")

    join_AB = A_rep.join(B_rep, ["h_y", "h_z", "y"])
    final_join = join_AB.join(C_rep, ["h_y", "h_z", "z"])

    return final_join.select("x", "y", "z", "w")


def sequential_binary_joins(A, B, C):
    temp_AB = A.join(B, "y")
    final_join = temp_AB.join(C, "z")
    return final_join.select("x", "y", "z", "w")


def sql_3way_join(spark, A, B, C):
    A.createOrReplaceTempView("A")
    B.createOrReplaceTempView("B")
    C.createOrReplaceTempView("C")

    query = """
        SELECT A.x, B.y, B.z, C.w
        FROM A
        JOIN B ON A.y = B.y
        JOIN C ON B.z = C.z
    """
    return spark.sql(query)


print("\n--- 1. One-step three-way join (Shares) ---")
t0 = time.time()
res1 = direct_3way_join(df_A, df_B, df_C, NUM_REDUCERS)
count1 = res1.count()
time1 = time.time() - t0
print(f"Result: {count1:,} rows | Time: {time1:.2f} s")

print("\n--- 2. Two binary joins in a row ---")
t0 = time.time()
res2 = sequential_binary_joins(df_A, df_B, df_C)
count2 = res2.count()
time2 = time.time() - t0
print(f"Result: {count2:,} rows | Time: {time2:.2f} s")

print("\n--- 3. SQL query (Catalyst) ---")
t0 = time.time()
res3 = sql_3way_join(spark, df_A, df_B, df_C)
count3 = res3.count()
time3 = time.time() - t0
print(f"Result: {count3:,} rows | Time: {time3:.2f} s")

spark.stop()

html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>PySpark Triadic Join Report</title>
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
    <h2>PySpark Triadic Join A(x,y) ⋈ B(y,z) ⋈ C(z,w)</h2>
    <div class="metrics">
        Dataset Size (N) per table: {N:,} <br>
        Target Reducers (r): {NUM_REDUCERS}
    </div>
    <table>
        <tr>
            <th>Approach</th>
            <th>Output Rows</th>
            <th>Execution Time (s)</th>
        </tr>
        <tr>
            <td>1-Step Multi-Way (Shares Algorithm)</td>
            <td>{count1:,}</td>
            <td>{time1:.2f}</td>
        </tr>
        <tr>
            <td>2-Step Sequential Joins</td>
            <td>{count2:,}</td>
            <td>{time2:.2f}</td>
        </tr>
        <tr>
            <td>SQL Query (Catalyst)</td>
            <td>{count3:,}</td>
            <td>{time3:.2f}</td>
        </tr>
    </table>
</body>
</html>
"""

with open("/out/report_B.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("\nHTML report saved to /out/report_B.html")
