# FUSE · Fairness-aware update screening

[Paper](https://arxiv.org/abs/2610.20264) · [Algorithm 1 (PDF)](https://arxiv.org/pdf/2610.20264) · [Server code](fuse.py) · [Worked example](demo.py) · [Tests](test_fuse.py)

A high-loss client can send a large update for a legitimate reason. How can a server screen the update when it only receives a single loss-weighted vector?

This repository releases the **server-side FUSE core** from our research implementation. It extracts the Gram-space NNLS solver, the two screening stages and loss-normalized aggregation into a standalone PyTorch function. Callers supply client updates, the trusted class references and their losses. The training harness, datasets, attack suite and experiment logs are outside this release.

## Try a round on CPU

Use a fresh Python 3.12 environment. The example needs no data or checkpoint.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest -v
```

Consider two trusted directions, the axes of the positive quadrant. The first two clients have the **same screened norm**. One update lies inside the cone. The other has a negative second coordinate, so its squared distance to the cone is 9 and its score is 9/25.

| Client | Screened coordinates | Norm | Mass | Cone score | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| 0, 3, 4 | (4, 3) | 5 | 7 | 0 | Retain |
| 1 | (4, −3) | 5 | 4 | 0.36 | Reject by cone distance |
| 2 | (40, 40) | 56.57 | 80 | 0 | Reject by scale |

With five clients and a budget of two, the scale screen removes client 2 first because 80 exceeds 2.5 × 7. The remaining rejection goes to client 1. With both class losses equal to one, the returned update is `[4.0, 3.0, 7.0]`. The third coordinate was never used for screening. Its value is the mean of 7, 6 and 8. This small example illustrates the arithmetic only.

## Use in a training loop

```python
from fuse import aggregate

result = aggregate(submissions, references, server_losses,
                   f=4, q=1.0, kappa=2.5, columns=classifier_columns)
if result.skip_reason is None:
    next_parameters = broadcast_parameters + result.delta
else:
    next_parameters = broadcast_parameters
```

- **submissions** is an `[n, D]` tensor. Each row is already weighted, $u_i=F_i(w)^q (w_i-w)$. Use the same flattening order as the broadcast parameter vector. Each client sends one vector.
- **columns** selects the coordinates for screening, using a slice or a one-dimensional long tensor. Omit it to screen all parameters.
- **references** is a `[C, d]` matrix of unweighted, trusted class updates in the selected coordinates. Each row corresponds to one column of the paper's $G$. Construct the references from the same broadcast model using the procedure in the paper.
- **server_losses** contains the $C$ trusted start-of-round losses in the same class order. The research runner stores these as float32. Supply all three tensors on one device as float32 or float64. The small constrained solve runs on CPU.
- **f** is the total number of clients to reject. The paper assumes $0 \leq f < n/2$. The API accepts $0 \leq f < n$ for diagnostics. Set it to zero in a known clean round. The exponent $q$ must be positive. The returned indices are zero-based.

## Reading the implementation

1. `_nonnegative_cone_metrics_from_gram` fits each screened vector using nonnegative coefficients. It factors the class Gram matrix, drops directions below numerical tolerance and solves a small NNLS problem. The score includes both energy outside the reference span and residual error inside the span.
2. `_screen` takes the coefficient sum as mass. It rejects the largest masses strictly above $\kappa$ times the interpolated median, up to the budget. It spends any remaining budget on the largest normalized squared cone distances. Ties follow PyTorch's sort order.
3. `aggregate` normalizes each retained coefficient vector by its mass and takes its dot product with the trusted class losses to estimate $\widetilde F_i$. The full update is

$$
\Delta = \frac{\sum_{i\in R}u_i}{\sum_{i\in R}\max(1,\widetilde F_i^q)}.
$$

Here $R$ is the retained set. The result exposes the stage decisions, masses, scores and denominator. A skipped round has a zero delta and a reason. The original implementation skips nonfinite inputs and undefined normalizations, including a retained mass, recovered loss or recovered fair scale at or below $\epsilon$. This wrapper also checks the full input and the final update for overflow. A rank-zero reference matrix raises a configuration error.

## Validation and limits

The tests compare the reduced solver with direct NNLS and cover scale priority, the strict threshold, median interpolation, full-vector aggregation, clean rounds and degenerate inputs. During extraction, 124 synthetic CPU cases matched the original aggregator's retained indices and model deltas, including 12 skipped rounds. That comparison used small in-memory model adapters. The public tests run independently of the research harness.

The geometric interpretation depends on representative trusted data. A large score alone does not establish malicious intent. See the [paper](https://arxiv.org/abs/2610.20264) for the assumptions and training results. Running this example does not reproduce the benchmark tables.

## Citation

```bibtex
@misc{sun2026fuse,
  author = {Tiantong Sun and Jinlin Liu and Xingru Wei and Zequan Fang and Wei Chen and Qiang Yang and Xiaojin Zhang},
  title = {{FUSE}: Fairness-aware Update Screening against Byzantine Exploitation in {$q$}-Fair Federated Learning},
  year = {2026},
  eprint = {2610.20264},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2610.20264}
}
```
