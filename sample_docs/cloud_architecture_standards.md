# Cloud Architecture Standards — Engineering Guidelines

## 1. Medallion Architecture
All data pipelines must follow the Bronze-Silver-Gold medallion pattern:

### Bronze Layer
- Raw data ingestion with minimal transformation
- Append-only with full lineage metadata
- Supported formats: CSV, Parquet, JSON, EBCDIC, TXT
- Storage: Azure Data Lake Storage Gen2 / Delta Lake

### Silver Layer
- Cleansed, validated, and deduplicated data
- Schema enforcement and type casting
- Business rule validation using DQX framework
- Incremental load patterns with watermark tracking

### Gold Layer
- Business-ready aggregated datasets
- Star schema modeling (fact + dimension tables)
- Optimized for analytical queries and ML training
- Schema contracts to prevent training-serving skew

## 2. Pipeline Orchestration
- Use Azure Data Factory for cloud-native orchestration
- Stonebranch for enterprise-level cross-workload scheduling
- Event-triggered automation for file-arrival processing
- All DAGs must include retry logic and failure alerts

## 3. CI/CD Standards
- Databricks Asset Bundles (DABs) for environment promotion
- Infrastructure-as-code for all pipeline configurations
- Mandatory code review before production deployment
- Automated testing in staging before promotion

## 4. Performance Guidelines
- Right-size Databricks cluster policies for cost optimization
- Apply Z-ordering on frequently filtered columns
- Use partition pruning for large Delta tables
- Data compression required for high-volume datasets
