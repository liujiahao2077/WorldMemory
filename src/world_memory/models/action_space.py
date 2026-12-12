"""Native robot coordinates and canonical pretraining interfaces."""

import torch
from torch import nn


class CoordinateAdapter(nn.Module):
    """Scatter normalized native coordinates into explicitly assigned model slots."""

    def __init__(self, native_dim, indices=()):
        super().__init__()
        self.native_dim = native_dim
        self.indices = tuple(indices)
        self.model_dim = 80 if self.indices else native_dim

    def encode(self, value):
        if value.shape[-1] != self.native_dim:
            raise ValueError("Native coordinate width differs from the configured mapping")
        if not self.indices:
            return value
        output = value.new_zeros(*value.shape[:-1], self.model_dim)
        output[..., list(self.indices)] = value
        return output

    def decode(self, value):
        if value.shape[-1] != self.model_dim:
            raise ValueError("Model coordinate width differs from the configured mapping")
        return value[..., list(self.indices)] if self.indices else value


class EmbodimentPrompt(nn.Module):
    """Prepend robot-specific tokens to the action expert's projected context."""

    def __init__(self, count, tokens, width):
        super().__init__()
        self.tokens, self.width = tokens, width
        self.embedding = nn.Embedding(count, tokens * width)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, context, valid, embodiment_id):
        if isinstance(embodiment_id, torch.Tensor):
            indices = embodiment_id.to(device=context.device, dtype=torch.long)
            if indices.shape != (context.shape[0],):
                raise ValueError("One embodiment ID is required per episode")
        else:
            indices = torch.full(
                (context.shape[0],), embodiment_id, device=context.device, dtype=torch.long
            )
        prompt = self.embedding(indices).reshape(-1, self.tokens, self.width).to(context.dtype)
        visible = valid.new_ones(context.shape[0], self.tokens)
        return torch.cat([prompt, context], 1), torch.cat([visible, valid], 1)
