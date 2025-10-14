"""
Template for defining a custom loss function compatible with the Tinker API
server expectations (inspired by tinker-api-reference.txt). This file is a
reference only; adjust based on your environment and available APIs.

Expected signature:

    def my_custom_loss(data: list[Datum], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]

- data: a list of Datum objects (see your SDK's `types.Datum`) corresponding to
  each example in the batch.
- logprobs: per-example tensors of per-token log-probabilities from the model.
- returns: (loss_tensor, scalars_dict)

You can import this function with a dotted path, or register it in whatever
plugin system your training stack uses.
"""

from __future__ import annotations

from typing import List, Tuple, Dict

try:
    import torch
except Exception:  # pragma: no cover - template only
    torch = None


def my_custom_loss(data, logprobs) -> Tuple["torch.Tensor", Dict[str, float]]:  # type: ignore[name-defined]
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch not installed; this is a template only")

    # Example: negative mean logprob over all active tokens, with a simple L2 penalty
    # Replace with your own weighting logic using fields from `data`.
    all_token_logprobs: List[torch.Tensor] = []
    for lp in logprobs:
        all_token_logprobs.append(lp.reshape(-1))

    cat = torch.cat(all_token_logprobs, dim=0)
    nll = -torch.mean(cat)
    reg = 1e-3 * torch.mean(cat**2)
    total = nll + reg
    scalars = {"nll": float(nll.detach().cpu().item()), "reg": float(reg.detach().cpu().item())}
    return total, scalars


if __name__ == "__main__":  # pragma: no cover
    print("This file is a template for server-side loss definitions.")
