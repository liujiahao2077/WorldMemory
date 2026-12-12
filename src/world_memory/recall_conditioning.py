"""Per-decision visual conditions for historical reconstruction."""

import torch


def sample_recall_context(probabilities, batch_size, device, *, generator=None):
    """Draw anchor, current, both or memory-only access for each sample.

    The two output columns enable anchor and current-image keys respectively.
    One draw is shared by every historical query and Transformer layer.
    """
    weights = torch.tensor(probabilities, dtype=torch.float32, device=device)
    choices = torch.multinomial(weights, batch_size, replacement=True, generator=generator)
    modes = torch.tensor(
        [[True, False], [False, True], [True, True], [False, False]], device=device
    )
    return modes[choices]
