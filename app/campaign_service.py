
import numpy as np


def optimize_campaign(uplift_scores, budget_percentage):
    """
    Select customers with the highest predicted uplift
    under a given campaign budget.

    budget_percentage: Percentage of customers that can be targeted.
    """

    if not 0 < budget_percentage <= 100:
        raise ValueError(
            "Budget percentage must be greater than 0 and at most 100."
        )

    if not uplift_scores:
        raise ValueError("At least one customer is required.")

    scores = np.asarray(uplift_scores, dtype=float)

    if not np.all(np.isfinite(scores)):
        raise ValueError("Uplift scores must be finite numbers.")

    total_customers = len(scores)

    # Calculate how many customers can be targeted
    budget_count = max(
        1,
        int(np.ceil(total_customers * budget_percentage / 100))
    )

    # Rank customers by predicted uplift, highest first
    ranked_indices = np.argsort(-scores, kind="stable")

    selected_indices = ranked_indices[:budget_count]

    selected_customers = []

    for rank, index in enumerate(selected_indices, start=1):
        selected_customers.append({
            "customer_id": int(index + 1),
            "rank": rank,
            "predicted_uplift": float(scores[index])
        })

    expected_incremental_visits = float(
        np.sum(scores[selected_indices])
    )

    return {
        "total_customers": total_customers,
        "budget_percentage": budget_percentage,
        "customers_to_target": budget_count,
        "targeted_customers": selected_customers,
        "expected_incremental_visits": expected_incremental_visits
    }
