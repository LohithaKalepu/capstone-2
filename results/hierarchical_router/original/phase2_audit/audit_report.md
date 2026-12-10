# Phase 2 router: sampling, power, and freeze audit

## Cohort coverage
|   year |   all_rows |   judged |   unjudged |   judged_rate |   dates |   judged_dates |   days_with_zero_calls |   days_all_calls |   min_daily_rate |   max_daily_rate |   median_daily_rate |
|-------:|-----------:|---------:|-----------:|--------------:|--------:|---------------:|-----------------------:|-----------------:|-----------------:|-----------------:|--------------------:|
|   2024 |       5693 |     2000 |       3693 |      0.351309 |     247 |            242 |                      5 |                0 |         0        |         0.608696 |            0.347826 |
|   2025 |       5607 |     5000 |        607 |      0.891742 |     244 |            244 |                      0 |               18 |         0.695652 |         1        |            0.913043 |

## Primary policy gate (2024 only)
- Selected ridge alpha: 10000
- 2024 out-of-fold 30% gain over expected random: -0.00005483
- 2024 date-bootstrap CI: [-0.00057401, +0.00044687]
- Gate passed: **False**; conservative deployment policy: **stat_only_fallback**.
- The learned ridge policy remains a research comparator even if the gate fails.

## Power diagnostics
|   year |   budget |    n |   weeks |   mean_delta |   sd_delta |   approx_independent_se |   random_assignment_week_bootstrap_se |   illustrative_mde_80pct_5pct | note                                                                                                               |
|-------:|---------:|-----:|--------:|-------------:|-----------:|------------------------:|--------------------------------------:|------------------------------:|:-------------------------------------------------------------------------------------------------------------------|
|   2024 |      0.1 | 2000 |      51 |   -0.0002234 |  0.0275967 |               0.0001851 |                             0.0001817 |                     0.0005086 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2024 |      0.2 | 2000 |      51 |   -0.0002234 |  0.0275967 |               0.0002468 |                             0.0002411 |                     0.0006752 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2024 |      0.3 | 2000 |      51 |   -0.0002234 |  0.0275967 |               0.0002828 |                             0.0002908 |                     0.0008142 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2024 |      0.5 | 2000 |      51 |   -0.0002234 |  0.0275967 |               0.0003085 |                             0.0003013 |                     0.0008436 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2025 |      0.1 | 5000 |      52 |    0.0013073 |  0.0306396 |               0.00013   |                             0.0001327 |                     0.0003714 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2025 |      0.2 | 5000 |      52 |    0.0013073 |  0.0306396 |               0.0001733 |                             0.0001811 |                     0.0005069 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2025 |      0.3 | 5000 |      52 |    0.0013073 |  0.0306396 |               0.0001986 |                             0.0001964 |                     0.0005498 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |
|   2025 |      0.5 | 5000 |      52 |    0.0013073 |  0.0306396 |               0.0002167 |                             0.0002091 |                     0.0005856 | Illustrative MDE under randomized allocation; not power for an unknown learned router; sampling bias not corrected |

The MDE is illustrative for a randomized selection policy under the observed week structure. It is NOT a rigorous power calculation for a learned context-dependent router, and does not adjust for how Claude calls were sampled.

## Sampling caveats
- A difference between judged and unjudged features does not prove nonrandom selection; balance does not prove random sampling.
- Confirm selection algorithm, eligibility filters, random seed, and whether calls were sampled by date, stock, direction, or confidence.
- For 2026, log random inclusion probabilities and retain all eligible observations for representativeness analysis.

## Next steps
- Confirm Claude sampling mechanism with Dhruv/Ryan.
- Freeze the model artifact and config; do not tune based on 2025.
- Arrange 2026 independent evaluation with forecast/context/Claude outputs.