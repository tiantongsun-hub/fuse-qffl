"""A five-client round. Run with python demo.py, no downloads needed."""

import torch

from fuse import aggregate


def main():
    # Only the first two coordinates participate in screening.
    updates = torch.tensor([[4.0,  3.0, 7.0],
                            [4.0, -3.0, 7.0],
                            [40.,  40., 0.0],
                            [4.0,  3.0, 6.0],
                            [4.0,  3.0, 8.0]])
    result = aggregate(updates, torch.eye(2), torch.tensor([1., 1.]),
                       columns=slice(0, 2), f=2)
    print("client  screened norm   mass    cone score   decision")
    for i, row in enumerate(updates):
        if i in result.scale_rejected:
            decision = "reject by scale"
        elif i in result.cone_rejected:
            decision = "reject by cone distance"
        else:
            decision = "retain"
        print(f"{i:>4}    {row[:2].norm():>10.2f}  {result.mass[i]:>6.2f}"
              f"      {result.cone_score[i]:>6.2f}     {decision}")
    print("Full update", result.delta.tolist())


if __name__ == "__main__":
    main()
