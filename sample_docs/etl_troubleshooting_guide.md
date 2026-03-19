# ETL Pipeline Troubleshooting Guide

## Common Issues and Resolutions

### 1. Data Skew in Spark Jobs
**Symptoms**: Job takes 4+ hours, one partition processes 10x more records
**Root Cause**: High-frequency key dominating join operations
**Resolution**:
- Apply salting technique: add random suffix to skewed key before join
- Re-aggregate results after join to remove salt
- Monitor partition size distribution in Spark UI

### 2. Schema Drift
**Symptoms**: Pipeline fails with "AnalysisException: cannot resolve column"
**Root Cause**: Upstream source changed schema without notification
**Resolution**:
- Enable schema evolution on Delta tables (mergeSchema = true)
- Add Great Expectations validation before transformation
- Set up schema change alerts via data observability pipeline

### 3. Stale Dashboard Data
**Symptoms**: Dashboards show yesterday's data in the morning
**Root Cause**: Nightly batch job timed out or failed silently
**Resolution**:
- Check Airflow task logs for timeout or OOM errors
- Implement incremental loads using watermark columns
- Add SLA monitoring with automatic alerts
- Enable Delta Lake Z-ordering on frequently queried columns

### 4. Memory Issues in Databricks
**Symptoms**: OutOfMemoryError during large transformations
**Root Cause**: Insufficient cluster memory or inefficient operations
**Resolution**:
- Avoid collecting DataFrames to driver (.collect())
- Use broadcast joins for small dimension tables
- Increase executor memory or switch to memory-optimized instances
- Repartition data before expensive operations

### 5. Slow Query Performance
**Symptoms**: Gold layer queries take minutes instead of seconds
**Root Cause**: Missing partition pruning or poor data layout
**Resolution**:
- Apply Z-ordering on filter columns (e.g., date, region)
- Use proper partitioning strategy (by date or high-cardinality key)
- Analyze query execution plans for full table scans
- Consider denormalization for frequently joined tables

## Escalation Path
1. L1: Data Engineer on-call — initial triage
2. L2: Senior Data Engineer — complex root cause analysis
3. L3: Platform Team — infrastructure-level issues
