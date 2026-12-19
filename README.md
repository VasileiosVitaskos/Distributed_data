```text
  d i s t r i b u t e d   d a t a  ::  all-pairs and three-way joins in pyspark

                          h(z) ->
                0     1     2     3     4     5
             +-----+-----+-----+-----+-----+-----+
   h(y)  0   |     |     |     |  C  |     |     |
             +-----+-----+-----+-----+-----+-----+
         1   |  A  |  A  |  A  | ABC |  A  |  A  |   <- an A(x,y) record with h(y) = 1
             +-----+-----+-----+-----+-----+-----+
         2   |     |     |     |  C  |     |     |
             +-----+-----+-----+-----+-----+-----+
         3   |     |     |     |  C  |     |     |
             +-----+-----+-----+-----+-----+-----+
         4   |     |     |     |  C  |     |     |
             +-----+-----+-----+-----+-----+-----+
                                  ^
                   a C(z,w) record with h(z) = 3
        a B(y,z) record with h(y) = 1, h(z) = 3 goes only to cell (1,3)
```

a university project for a distributed systems course. two classic
problems of map-reduce style computing, each solved three ways in pyspark
and timed:

- `A_part.py`: all-pairs matching, every record paired with every other.
- `B_part.py`: the three-way join A(x,y) ⋈ B(y,z) ⋈ C(z,w).

the theory is from chapter 2 of
[mining of massive datasets](http://www.mmds.org/) (leskovec, rajaraman,
ullman) and the papers of afrati and ullman.


## three words that are easy to mix up

the course talks about map-reduce, the code runs on spark, and the same
words mean different things in the two.

- **reducer (map-reduce model).** one key plus all the rows sent to that
  key. the theory counts these: how many keys, how many rows each one
  gets, how many times each row is copied.
- **partition / task (spark).** the real units of parallel work. here
  r = 2 x cpu cores, set through `spark.sql.shuffle.partitions`. many
  model reducers share one partition.
- **group / cell.** what the algorithms below build by hand, with `hash`
  or `%`. this is not spark's `bucketBy`, which is a table storage feature
  and is not used here.

the "reducers" column in `report_A.html` counts model reducers (keys),
not spark tasks.


## part A: all-pairs matching

n records (a disease name and a number of patients). output every
unordered pair of records once, with the difference in patients. that is
n(n-1)/2 pairs, so for n = 1,000,000 almost 500 billion.

**naive.** join the table with itself on `a.id < b.id`. the condition
keeps each unordered pair once and drops a record paired with itself.
spark has no hash or sort trick for `<`, so it plans a nested-loop join
(`BroadcastNestedLoopJoin` or `CartesianProduct`). in the model, this is
one reducer per pair.

**sql.** the same query written in sql. it goes through the same
optimizer (catalyst), so it gets the same kind of plan. `A_part.py`
prints the plan.

**group-based.** split the records into g groups by hashing the name,
and make one cell for every pair of groups (i, j) with i <= j:

```text
          j:    0      1      2      3
    i:  0    [0,0]  [0,1]  [0,2]  [0,3]
        1           [1,1]  [1,2]  [1,3]      a record of group 1 goes to
        2                  [2,2]  [2,3]      row 1 and column 1:
        3                         [3,3]      [0,1] [1,1] [1,2] [1,3]
```

a record of group k is copied to the g cells of row k and column k, so
every two records meet in exactly one cell. inside a cell the join is on
equality of (i, j), which spark handles with its normal join machinery.
the cells on the diagonal see each pair twice and every record with
itself, so a filter on the id keeps one.

this is the trade-off the theory is about. fewer groups means fewer
copies of each record but bigger cells, more groups means the opposite.
with g groups each record goes to g cells and a cell gets about 2n/g
rows. afrati et al. show that no scheme can do much better: for the same
cell size, the copies are within a factor of two of the lower bound. the
code picks g = √(n / r).

on one machine with 16 threads (r = 32), n = 1,000,000 (`report_A.html`):

    approach      pairs              time (s)   model reducers
    naive         499,999,500,000    5583.53    499,999,500,000
    group-based   499,999,500,000     375.29             15,576   (g = 176)
    sql           499,999,500,000    5480.00    auto

all three produce the same pairs, so none of them saves work on the
output itself. the difference is how well spark can split the work.


## part B: three-way join

three tables of n rows each, keys y and z drawn at random from
0 ... 99,999.

**two binary joins.** A ⋈ B on y, then the result ⋈ C on z. two rounds:
the intermediate table A ⋈ B is shuffled again in the second one.

**sql.** the same joins as one sql query. it goes through the same
optimizer as the code above. catalyst's cost-based join reordering is off
by default in spark, so expect the same plan and the same time.

**one-step join (the shares algorithm, afrati and ullman).** build a grid
of s_y x s_z cells, the picture at the top, with h(y) = y mod s_y and
h(z) = z mod s_z. a record of B knows both y and z, so it goes to exactly
one cell. a record of A knows y but not z, so it is copied to every cell
of its grid row. a record of C knows z but not y, so it is copied to
every cell of its grid column. every A, B, C that join meet in one cell,
in one round, and no intermediate table is shuffled. when A and C have
the same size the best grid is square. with r = 32 the code rounds it to
5 x 6 = 30 cells.

the cost that matters is how many rows travel:

    one step     |A| s_z + |B| + |C| s_y
    two steps    |A| + |B| + |A ⋈ B| + |C|

so the one-step join only wins when A ⋈ B is big. here it is not: with n
rows and 100,000 possible values of y, A ⋈ B has about n x n / 100,000
rows, about the same as one table when n = 100,000. the grid copies A six
times and C five times, so it moves more data than the two joins do.
the times agree with that (`report_B.html`, n = 100,000, r = 32):

    approach               output rows   time (s)
    one step (shares)          100,274       1.26
    two binary joins           100,274       0.32
    sql                        100,274       0.28

with tables this small spark may also decide to broadcast instead of
shuffle (send a full copy of the small table to every worker). to compare
shuffle against shuffle, add
`.config("spark.sql.autoBroadcastJoinThreshold", "-1")` to the session.


## data

both scripts make their data with `spark.range(n)` plus random columns,
so the records are created on the workers. nothing is built as a python
list on the driver and sent over, which is slow and limited by the
driver's memory.
everything is cached and counted before the timers start.


## run it

**github actions.** the workflow `Execute PySpark Joins` runs on every
push to main, or by hand from the actions tab (run workflow). it builds
the docker image and runs both parts with small defaults (n = 10,000 for
A, 100,000 for B), as a check that everything runs.

**docker, locally.** the html reports are written to the folder you
mount.

    docker build -t pyspark-assignment .
    docker run --rm -v "${PWD}:/out" pyspark-assignment python A_part.py
    docker run --rm -v "${PWD}:/out" pyspark-assignment python B_part.py

bigger runs take n from the environment:

    docker run --rm -e N=1000000 -v "${PWD}:/out" pyspark-assignment python A_part.py

for n above about 10 million, raise `spark.driver.memory` in the scripts
and, on mac or windows, the memory docker desktop is allowed to use.
leave free disk space too, spark spills shuffle data to disk.


## files

    A_part.py         all-pairs: naive, sql, group-based
    B_part.py         three-way join: shares, two binary joins, sql
    report_A.html     timings of part A, n = 1,000,000
    report_B.html     timings of part B, n = 100,000
    Dockerfile        python 3.11 + java + pyspark
    .github/          the actions workflow


## license

GPL-3.0, see `LICENSE`.
