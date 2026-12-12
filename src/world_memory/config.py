"""WorldMemory architecture and benchmark interfaces."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass
class ModelConfig:
    width: int = 3072
    action_width: int = 1024
    ffn: int = 14336
    action_ffn: int = 4096
    layers: int = 30
    heads: int = 24
    head_dim: int = 128
    time_dim: int = 256
    text_dim: int = 4096
    latent_channels: int = 96
    embodiment_count: int = 28
    embodiment_tokens: int = 8
    memory_tokens: int = 128
    history_queries: int = 4
    checkpoint_blocks: bool = True


@dataclass
class CodecConfig:
    checkpoint: str
    phoenix_encoder: str
    csvae_checkpoint: str
    precision = "bf16"


@dataclass
class TextConfig:
    checkpoint: str
    tokenizer: str
    max_length = 128


@dataclass
class DataConfig:
    manifest: str
    normalization: str
    cache_dir: str
    vae_cache_dir: str
    views: list[str]
    camera_slots: list[int]
    main_view: str
    control_frequency: float
    execute_actions: int
    action_dim: int
    state_dim: int
    encoded_state_dim: int
    action_indices: list[int]
    state_indices: list[int]
    embodiment_id: int
    embodiment_name: str
    image_resize: str
    action_encoding: str
    state_encoding: str
    action_normalization: str
    state_normalization: str
    split = "train"
    action_horizon = 32
    relative_action_dims = 0
    image_size = 256
    hold_last = True
    recall_stride = 10
    future_offsets = (0, 4, 8, 12, 16, 20, 24, 28, 32)


@dataclass
class TrainConfig:
    batch_size: int = 4
    max_steps: int = 50_000
    seed: int = 42
    learning_rate: float = 5e-5
    weight_decay = 0.01
    adam_betas = (0.9, 0.95)
    max_grad_norm = 1.0
    min_lr_ratio = 0.01
    warmup_ratio = 0.05
    recall_condition_probabilities = (0.3, 0.3, 0.3, 0.1)


@dataclass
class Config:
    benchmark: str
    data: DataConfig
    codec: CodecConfig
    text: TextConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    video_shift = 6.0
    action_shift = 1.0
    denoising_steps = 10


def make_config(benchmark, data=None, assets="pretrained"):
    root = Path(data) if data else Path("data") / benchmark
    assets = Path(assets)
    files = dict(
        manifest=str(root / "manifest.json"),
        normalization=str(root / "normalization.json"),
        cache_dir=str(root / "text"),
        vae_cache_dir=str(root / "phoenix"),
    )
    if benchmark == "rmbench":
        joints = [0, 1, 2, 3, 4, 5, 16, 40, 41, 42, 43, 44, 45, 56]
        interface = DataConfig(
            **files,
            views=["head", "left_wrist", "right_wrist"],
            camera_slots=[],
            main_view="head",
            control_frequency=1 / 0.06,
            execute_actions=32,
            action_dim=14,
            state_dim=14,
            encoded_state_dim=14,
            action_indices=joints,
            state_indices=joints,
            embodiment_id=2,
            embodiment_name="arx_x5",
            image_resize="bilinear_antialias",
            action_encoding="native",
            state_encoding="native",
            action_normalization="zscore",
            state_normalization="zscore",
        )
    elif benchmark == "robomemarena":
        interface = DataConfig(
            **files,
            views=["front", "wrist"],
            camera_slots=[0, 2],
            main_view="front",
            control_frequency=20,
            execute_actions=10,
            action_dim=7,
            state_dim=15,
            encoded_state_dim=17,
            action_indices=[47, 48, 49, 50, 51, 52, 56],
            state_indices=list(range(40, 57)),
            embodiment_id=0,
            embodiment_name="franka_panda",
            image_resize="phoenix_bicubic",
            action_encoding="libero_flu_bi",
            state_encoding="libero_flu_bi",
            action_normalization="minmax",
            state_normalization="minmax",
        )
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    vae = assets / "vae/Wan2.2_VAE.safetensors"
    if not vae.is_file():
        vae = vae.with_suffix(".pth")
    return Config(
        benchmark,
        interface,
        CodecConfig(
            str(vae),
            str(assets / "phoenix/encoder.pt"),
            str(assets / "phoenix/csvae.pt"),
        ),
        TextConfig(
            str(assets / "text/models_t5_umt5-xxl-enc-bf16.pth"), str(assets / "text/tokenizer")
        ),
    )
