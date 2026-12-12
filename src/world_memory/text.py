"""Frozen native UMT5 text encoding with deterministic fixed-length padding."""

import torch
from torch import nn

from .config import TextConfig


class TextEncoder(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        from .vendor.t5 import HuggingfaceTokenizer, WanTextEncoder

        self.config = config
        self.tokenizer = HuggingfaceTokenizer(
            config.tokenizer, seq_len=config.max_length, clean="whitespace", local_files_only=True
        )
        with torch.device("meta"):
            self.backbone = WanTextEncoder()
        payload = torch.load(config.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.backbone.load_state_dict(payload, strict=True, assign=True)
        self.backbone.to(torch.bfloat16)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, prompts):
        tokens, mask = self.tokenizer(prompts, return_mask=True, add_special_tokens=True)
        device = next(self.backbone.parameters()).device
        tokens, mask = tokens.to(device), mask.to(device)
        features = self.backbone(tokens, mask)
        return features * mask[:, :, None], mask.bool()
