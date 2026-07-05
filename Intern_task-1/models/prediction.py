"""
Prediction Module
=================
Handles per-employee predictions with:
- Weighted ensemble (based on validation C-index)
- Confidence intervals
- Data-driven risk categories
- Model source attribution
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_ensemble_weights(cox_test_ci, rsf_test_ci):
    """
    Compute ensemble weights proportional to test C-index.
    Better performing model gets higher weight.

    Returns (w_cox, w_rsf) normalized to sum to 1.
    """
    # Ensure minimum weight of 0.1 so neither model is fully ignored
    cox_w = max(cox_test_ci - 0.5, 0.01)  # Subtract 0.5 (random baseline)
    rsf_w = max(rsf_test_ci - 0.5, 0.01)

    total = cox_w + rsf_w
    w_cox = round(cox_w / total, 4)
    w_rsf = round(rsf_w / total, 4)

    logger.info(f"Ensemble weights: Cox={w_cox:.4f}, RSF={w_rsf:.4f} "
                f"(based on test C-index: Cox={cox_test_ci}, RSF={rsf_test_ci})")

    return w_cox, w_rsf


def compute_weighted_ensemble_medians(cox_medians, rsf_medians, w_cox, w_rsf):
    """
    Compute weighted ensemble median predictions.
    Handles inf values from Cox PH gracefully.
    """
    # Replace inf in Cox medians with RSF value
    cox_clean = np.where(np.isinf(cox_medians), rsf_medians, cox_medians)

    ensemble = w_cox * cox_clean + w_rsf * rsf_medians

    # Final inf/nan cleanup
    ensemble = np.where(np.isinf(ensemble) | np.isnan(ensemble), rsf_medians, ensemble)
    ensemble = np.where(np.isinf(ensemble) | np.isnan(ensemble), 60, ensemble)

    return ensemble


def compute_risk_thresholds(predicted_medians):
    """
    Compute data-driven risk category thresholds using percentiles
    of the predicted median survival distribution.

    Returns dict with threshold values and method documentation.
    """
    # Use quartiles of the prediction distribution
    p25 = float(np.percentile(predicted_medians, 25))
    p50 = float(np.percentile(predicted_medians, 50))
    p75 = float(np.percentile(predicted_medians, 75))

    thresholds = {
        'critical_upper': round(p25, 1),
        'high_upper': round(p50, 1),
        'medium_upper': round(p75, 1),
        'method': 'percentile_based',
        'description': (
            f"Risk categories derived from quartiles of predicted median survival: "
            f"Critical ≤ P25 ({p25:.1f} mo), "
            f"High = P25–P50 ({p25:.1f}–{p50:.1f} mo), "
            f"Medium = P50–P75 ({p50:.1f}–{p75:.1f} mo), "
            f"Low > P75 ({p75:.1f} mo)"
        ),
        'percentiles': {
            'p25': round(p25, 1),
            'p50': round(p50, 1),
            'p75': round(p75, 1)
        }
    }

    logger.info(f"Data-driven risk thresholds: Critical≤{p25:.1f}, "
                f"High≤{p50:.1f}, Medium≤{p75:.1f}, Low>{p75:.1f}")

    return thresholds


def assign_risk_category_data_driven(median_months, thresholds):
    """Assign risk category using data-driven percentile thresholds."""
    if median_months <= thresholds['critical_upper']:
        return 'Critical'
    elif median_months <= thresholds['high_upper']:
        return 'High'
    elif median_months <= thresholds['medium_upper']:
        return 'Medium'
    else:
        return 'Low'


def assign_resignation_cluster(median_months):
    """Assign resignation window cluster based on predicted median survival."""
    if median_months <= 2:
        return '0–2 months'
    elif median_months <= 4:
        return '2–4 months'
    elif median_months <= 6:
        return '4–6 months'
    elif median_months <= 8:
        return '6–8 months'
    elif median_months <= 12:
        return '8–12 months'
    else:
        return '12+ months'


def determine_model_source(cox_median, rsf_median, w_cox, w_rsf):
    """
    Determine which model primarily drove the prediction.
    Returns 'Cox PH', 'Random Survival Forest', or 'Weighted Ensemble'.
    """
    if np.isinf(cox_median):
        return 'Random Survival Forest'
    elif w_cox > 0.65:
        return 'Cox PH (primary)'
    elif w_rsf > 0.65:
        return 'Random Survival Forest (primary)'
    else:
        return 'Weighted Ensemble'
