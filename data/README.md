# Data availability

## Raw and cleaned market data
The source files are Parquet rather than CSV. See [raw/README.md](raw/README.md) and [processed/README.md](processed/README.md) for source locations and expected local paths. The original source is the [project data folder](https://drive.google.com/drive/folders/1zHGbrk-7FY4u6yrknMZO8teCzatAj2JA).

## Engineered inputs and intermediate outputs
The [reproducibility archive](https://drive.google.com/drive/folders/1YqDj7nHgyIarGxqiDSDIYo5HaUTR-HNc) contains 25 larger artifacts. Download all numbered ZIP parts and the parts manifest, concatenate in numeric order, then extract at the repository root. Verify each restored artifact against `artifact_manifest.csv`. The primary forecasting CSV is `data/processed/engineered_stock_long.csv`.

The source data are linked rather than duplicated in Git. Redistribution rights and external reviewer access have not yet been verified. Do not regenerate historical snapshots from live data and assume they are identical.
