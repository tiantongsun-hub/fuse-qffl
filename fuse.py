"""FUSE server update for q-fair federated learning (arXiv:2610.20264).

The Gram-space solver, two selection stages and loss normalization are
extracted from the research implementation. All input vectors are rows.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from scipy.optimize import nnls


@dataclass(frozen=True)
class Round:
    """Add delta to the broadcast parameters. Indices refer to input rows."""

    delta: torch.Tensor
    retained: list[int]
    scale_rejected: list[int]
    cone_rejected: list[int]
    mass: torch.Tensor
    cone_score: torch.Tensor
    denominator: float | None
    skip_reason: str | None = None


def _nonnegative_cone_metrics_from_gram(
    updates: torch.Tensor,
    references: torch.Tensor,
    rtol: float,
    eps: float,
):
    """Compute exact truncated-span cone distances using only a small Gram NNLS.

    For v=Proj_span(G)(u), Pythagoras gives
      min_{a>=0} ||u-aG||^2 = ||u-v||^2 + min_{a>=0} ||v-aG||^2.
    The second minimization is solved in rank(G) dimensions. The wide
    parameter-space design matrix is never passed to NNLS.
    """
    references64 = references.to(torch.float64)
    updates64 = updates.to(torch.float64)
    gram = references64 @ references64.transpose(0, 1)
    rhs = updates64 @ references64.transpose(0, 1)
    update_energy = updates64.square().sum(dim=1)

    gram_np = gram.detach().cpu().numpy()
    rhs_np = rhs.detach().cpu().numpy()
    update_energy_np = update_energy.detach().cpu().numpy()
    eigenvalues, eigenvectors = np.linalg.eigh(gram_np)
    largest = float(np.max(eigenvalues)) if eigenvalues.size else 0.0
    keep = eigenvalues > max(largest * float(rtol) ** 2, 0.0)
    if not bool(np.any(keep)):
        raise ValueError("FUSE class reference Gram matrix has numerical rank zero")

    kept_values = eigenvalues[keep]
    kept_vectors = eigenvectors[:, keep]
    sqrt_values = np.sqrt(kept_values)
    # factor.T @ factor = G G^T on the retained numerical subspace.
    factor = sqrt_values[:, None] * kept_vectors.T

    cone_coefficients = []
    orthogonal_ratios = []
    within_cone_ratios = []
    total_cone_ratios = []
    for client_rhs, client_energy in zip(rhs_np, update_energy_np):
        # Coordinates of the orthogonal span projection in the factor space.
        target = (kept_vectors.T @ client_rhs) / sqrt_values
        coefficient, residual_norm = nnls(factor, target)
        denominator = max(float(client_energy), float(eps))
        projected_energy = float(np.dot(target, target))
        orthogonal_energy = max(float(client_energy) - projected_energy, 0.0)
        within_energy = float(residual_norm) ** 2
        cone_coefficients.append(coefficient)
        orthogonal_ratios.append(orthogonal_energy / denominator)
        within_cone_ratios.append(within_energy / denominator)
        total_cone_ratios.append(
            (orthogonal_energy + within_energy) / denominator
        )

    device = updates.device
    return (
        torch.as_tensor(
            np.stack(cone_coefficients), dtype=torch.float64, device=device
        ),
        torch.as_tensor(orthogonal_ratios, dtype=torch.float64, device=device),
        torch.as_tensor(within_cone_ratios, dtype=torch.float64, device=device),
        torch.as_tensor(total_cone_ratios, dtype=torch.float64, device=device),
    )


def _screen(cone_coefficient_l1, score, f, kappa):
    """Spend one budget across the scale screen and the cone screen."""
    cone_coefficient_l1_median = torch.quantile(
        cone_coefficient_l1, 0.5
    )
    scale_screen_threshold = (
        kappa
        * cone_coefficient_l1_median
    )
    rejected = torch.zeros_like(score, dtype=torch.bool)
    scale_screen_stage_indices = []
    cone_stage_indices = []

    if f:
        scale_metric = cone_coefficient_l1
        scale_threshold = scale_screen_threshold
        upper_candidates = torch.nonzero(
            (scale_metric > scale_threshold) & ~rejected,
            as_tuple=False,
        ).flatten()
        remaining_budget = f
        if remaining_budget and upper_candidates.numel():
            order = torch.argsort(
                scale_metric[upper_candidates],
                descending=True,
            )
            chosen = upper_candidates[order[:remaining_budget]]
            rejected[chosen] = True
            scale_screen_stage_indices = chosen.tolist()

        remaining_budget = (
            f - int(rejected.sum().item())
        )
        if remaining_budget:
            remaining = torch.nonzero(
                ~rejected, as_tuple=False
            ).flatten()
            order = torch.argsort(
                score[remaining],
                descending=True,
            )
            chosen = remaining[
                order[:remaining_budget]
            ]
            rejected[chosen] = True
            cone_stage_indices = chosen.tolist()

    accepted_indices = (
        (~rejected)
        .nonzero(as_tuple=False)
        .flatten()
        .tolist()
    )
    return accepted_indices, scale_screen_stage_indices, cone_stage_indices


@torch.no_grad()
def aggregate(
    submissions: torch.Tensor,
    references: torch.Tensor,
    server_losses: torch.Tensor,
    *,
    f: int,
    q: float = 1.0,
    kappa: float = 2.5,
    columns: slice | torch.Tensor | None = None,
    eps: float = 1e-10,
    rtol: float = 1e-5,
) -> Round:
    """Run FUSE on one round of already fairness-weighted client deltas.

    submissions [n, D] holds F_i**q * (w_i - w). Select screening columns
    from these same submissions. references [C, d] holds unweighted trusted
    class deltas in this column order. server_losses [C] holds the corresponding
    losses at w. Use f=0 for a known clean round. See README for skip behavior.
    """
    if submissions.ndim != 2 or not submissions.numel():
        raise ValueError("submissions must be a nonempty [n, D] tensor")
    if not isinstance(f, int) or isinstance(f, bool) or not 0 <= f < len(submissions):
        raise ValueError("f must be an integer in [0, n)")
    if not all(math.isfinite(x) and x > 0 for x in (q, kappa, eps, rtol)) or rtol >= 1:
        raise ValueError("q, kappa, eps and rtol must be positive and finite, rtol < 1")
    for x in (submissions, references, server_losses):
        if x.dtype not in (torch.float32, torch.float64) or x.device != submissions.device:
            raise ValueError("use float32 or float64 inputs on one device")
    if columns is None:
        fair_updates = submissions
    elif isinstance(columns, slice):
        fair_updates = submissions[:, columns]
    elif isinstance(columns, torch.Tensor) and columns.ndim == 1 and columns.dtype == torch.long:
        fair_updates = submissions.index_select(1, columns.to(submissions.device))
    else:
        raise ValueError("columns must be a slice or a 1D long tensor")
    if references.ndim != 2 or not references.numel() or references.size(1) != fair_updates.size(1):
        raise ValueError("references must be [C, d] in the selected column order")
    if server_losses.shape != (len(references),):
        raise ValueError("expected one server loss per reference")
    zero = submissions.new_zeros(submissions.size(1))
    if not all(bool(torch.isfinite(x).all()) for x in (submissions, references, server_losses)):
        empty = submissions.new_empty(0)
        return Round(zero, [], [], [], empty, empty, None, "nonfinite_input")
    if bool((server_losses < 0).any()):
        raise ValueError("server losses must be nonnegative")

    # The original runner reads trusted losses as float32 before widening.
    server_losses = server_losses.to(torch.float32).to(references)
    nonnegative_cone_coefficients, _, _, score = _nonnegative_cone_metrics_from_gram(
        fair_updates, references, rtol, eps
    )
    cone_coefficient_l1 = nonnegative_cone_coefficients.sum(dim=1)
    accepted_indices, by_scale, by_cone = _screen(cone_coefficient_l1, score, f, kappa)

    def result(delta, denominator=None, reason=None):
        return Round(delta, accepted_indices, by_scale, by_cone, cone_coefficient_l1,
                     score, denominator, reason)

    def skip_aggregation(reason):
        return result(zero, reason=reason)

    # Screen in the chosen block, aggregate the original full submissions.
    retained_u = submissions[accepted_indices]
    retained_cone_coefficients = nonnegative_cone_coefficients[
        accepted_indices
    ].to(device=retained_u.device, dtype=torch.float64)
    retained_cone_l1 = retained_cone_coefficients.sum(dim=1)
    if (
        not bool(torch.isfinite(retained_cone_l1).all())
        or bool((retained_cone_l1 <= eps).any())
    ):
        return skip_aggregation(
            "nonpositive_nonnegative_cone_coefficient_mass"
        )
    recovered_composition_p = (
        retained_cone_coefficients
        / retained_cone_l1.unsqueeze(1)
    )
    recovered_loss_from_l1 = (
        recovered_composition_p
        @ server_losses.to(
            device=retained_u.device,
            dtype=torch.float64,
        )
    )
    if (
        not bool(torch.isfinite(recovered_loss_from_l1).all())
        or bool((recovered_loss_from_l1 <= eps).any())
    ):
        return skip_aggregation(
            "nonpositive_or_nonfinite_server_composition_loss"
        )
    recovered_scale_for_h = recovered_loss_from_l1.pow(q)
    if (
        not bool(torch.isfinite(recovered_scale_for_h).all())
        or bool((recovered_scale_for_h <= eps).any())
    ):
        return skip_aggregation(
            "nonpositive_or_nonfinite_recovered_fair_scale"
        )
    loss_normalization_exponent = q
    loss_normalization_weights = torch.pow(
        recovered_loss_from_l1 / 1.0,
        loss_normalization_exponent,
    ).clamp_min(1.0)
    aggregation_denominator = loss_normalization_weights.sum()
    aggregate_u = (
        retained_u.to(torch.float64).sum(dim=0)
        / aggregation_denominator
    ).to(retained_u.dtype)
    if not bool(torch.isfinite(aggregation_denominator)) or not bool(torch.isfinite(aggregate_u).all()):
        return skip_aggregation("nonfinite_aggregate")
    return result(aggregate_u, float(aggregation_denominator))
