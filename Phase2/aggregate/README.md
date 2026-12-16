# Aggregate evaluation data

All CSVs contain cohort-level statistics only. No subject rows, IDs, scan dates, demographics, volumes, images, or maps are included.

- `brlp_metrics_summary.csv`: n, mean and sample SD for the 11 reported metrics.
- `persistence_metrics_summary.csv`: n, mean and sample SD for the 9 applicable metrics. Uncertainty is not defined for persistence.
- `paper_comparison.csv`: seven primary metrics, BrLP and persistence aggregate results, published Table 2 internal single-image values, differences, directional comparison, Table 1 DCM+LAS and Table 3 external single-image reference values.
- `uncertainty_comparison.csv`: pilot and paper voxel-uncertainty Spearman aggregate correlation.

Regional MAE is in percentage points; standard deviation uses ddof=1. The published-SD comparison is descriptive only. See [the report](../REPORT.md) for differing cohorts/conditioning/protocols. The two charts in [figures](../figures/) were generated from these aggregate values.
