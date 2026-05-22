# PRIORART Redundancy Analysis

**Generated**: 2026-01-09T15:25:34.357315

## Summary

- **Exact duplicate groups**: 1 (3 files)
- **Near-duplicate pairs** (fingerprint similarity > 0.999): 15

## Exact Duplicate Groups

These method combinations produce byte-for-byte identical outputs:

### Group 1 (hash: `be8079800703...`)

- `power_spectrum_n_bins10` + `minkowski_n_thresholds5`
- `power_spectrum_n_bins20` + `minkowski_n_thresholds5`
- `power_spectrum_n_bins50` + `minkowski_n_thresholds5`

## Near-Duplicate Pairs

These pairs have extremely similar statistical fingerprints:

| File 1 | File 2 | Similarity |
|--------|--------|------------|
| `spectral_index___higher_moments.npy...` | `spectral_index___minkowski_n_thresholds1...` | 1.0000 |
| `spectral_index___higher_moments.npy...` | `spectral_index___minkowski_n_thresholds2...` | 1.0000 |
| `spectral_index___higher_moments.npy...` | `spectral_index___minkowski_n_thresholds5...` | 1.0000 |
| `spectral_index___minkowski_n_thresholds1...` | `spectral_index___minkowski_n_thresholds2...` | 1.0000 |
| `spectral_index___minkowski_n_thresholds1...` | `spectral_index___minkowski_n_thresholds5...` | 1.0000 |
| `spectral_index___minkowski_n_thresholds2...` | `spectral_index___minkowski_n_thresholds5...` | 1.0000 |
| `power_spectrum_n_bins10___minkowski_n_th...` | `power_spectrum_n_bins20___minkowski_n_th...` | 1.0000 |
| `power_spectrum_n_bins10___minkowski_n_th...` | `power_spectrum_n_bins50___minkowski_n_th...` | 1.0000 |
| `power_spectrum_n_bins20___minkowski_n_th...` | `power_spectrum_n_bins50___minkowski_n_th...` | 1.0000 |
| `power_spectrum_n_bins20___minkowski_n_th...` | `power_spectrum_n_bins50___minkowski_n_th...` | 1.0000 |
| `power_spectrum_n_bins20___minkowski_n_th...` | `power_spectrum_n_bins50___minkowski_n_th...` | 1.0000 |
| `power_spectrum_n_bins50___minkowski_n_th...` | `power_spectrum_n_bins50___minkowski_n_th...` | 1.0000 |
| `power_spectrum_n_bins10___basic_stats.np...` | `power_spectrum_n_bins20___basic_stats.np...` | 0.9998 |
| `power_spectrum_n_bins10___higher_moments...` | `power_spectrum_n_bins20___higher_moments...` | 0.9996 |
| `power_spectrum_n_bins20___basic_stats.np...` | `power_spectrum_n_bins50___basic_stats.np...` | 0.9995 |

## Correlation Verification

Actual array correlations for sampled near-duplicate pairs:

- **Pairs with r > 0.99**: 7
- **Pairs with 0.95 < r <= 0.99**: 0

## Parameter Sensitivity

Methods with LOW sensitivity produce similar outputs regardless of other parameters (candidates for pruning).

### Stage 2 Methods (by variation)

| Method | Variation |
|--------|----------|
| `minkowski_n_thresholds5` | 0.3547 |
| `higher_moments` | 0.3690 |
| `basic_stats` | 0.4090 |
| `minkowski_n_thresholds10` | 0.5317 |
| `minkowski_n_thresholds20` | 0.5576 |

## Recommendations

1. **2 files can be pruned** (exact duplicates - keep one per group)
2. **Review 15 near-duplicate pairs** for potential consolidation
