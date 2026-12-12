import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from world_memory.batching import BatchBuilder
from world_memory.checkpoints import load_checkpoint, save_checkpoint
from world_memory.config import make_config
from world_memory.control_encoding import LIBERO_FRAME_CONTRACT
from world_memory.data.streams import Frame
from world_memory.inference import Policy
from world_memory.models.world import WorldActionModel, generated_mask
from world_memory.normalization import Normalization, action_recipe
from world_memory.train import make_streams, training_step


def example(benchmark):
    torch.manual_seed(11)
    cfg = make_config(benchmark)
    m, d = cfg.model, cfg.data
    m.width, m.action_width, m.text_dim, m.time_dim = 64, 32, 32, 16
    m.layers, m.heads, m.head_dim = 3, 4, 16
    m.ffn, m.action_ffn = 96, 64
    d.image_size = 32
    s = {
        "recipe": action_recipe(cfg),
        "methods": {"state": d.state_normalization, "actions": d.action_normalization},
    }
    if benchmark == "rmbench":
        s.update(
            {
                key: [val] * 14
                for key, val in [
                    ("action_mean", 0),
                    ("action_std", 1),
                    ("state_mean", 0),
                    ("state_std", 1),
                ]
            }
        )
    else:
        s.update(
            frame_contract=json.loads(json.dumps(LIBERO_FRAME_CONTRACT)),
            action_min=[-1] * 7,
            action_max=[1] * 7,
            state_min=[-1] * 17,
            state_max=[1] * 17,
        )
    return (
        cfg,
        Normalization(s).validate(cfg),
        {"pick": (torch.randn(6, m.text_dim), torch.ones(6, dtype=torch.bool))},
    )


class Store:
    def __init__(self, d):
        self.manifest = SimpleNamespace(
            episodes=[
                dict(id="0", task="task01", instruction="pick", length=100, fps=d.control_frequency)
            ]
        )
        self.t = np.arange(100) / d.control_frequency
        self.x = {
            "actions": np.zeros((100, d.action_dim), np.float32),
            "proprio": np.zeros((100, d.state_dim), np.float32),
        }

    def timestamps(self, i):
        return self.t

    def numeric(self, i, key):
        return self.x[key]


class Clips:
    def __init__(self, *args):
        pass

    def get(self, episode, indices, main=False):
        return torch.randn(96, 1 + len(indices) // 4, 2, 2 if main else 6)

    def encode(self, clip):
        return torch.zeros(clip.shape[0], 96, 1, 2, 2)


@pytest.mark.parametrize("benchmark", ["rmbench", "robomemarena"])
def test_post_training_and_rollout(benchmark, tmp_path, monkeypatch):
    monkeypatch.setattr("world_memory.batching.VideoCache", Clips)
    cfg, norm, text = example(benchmark)
    d = cfg.data
    model = WorldActionModel(cfg)
    builder = BatchBuilder(cfg, Store(d), text, norm, torch.device("cpu"))
    states = [None]
    for i in range(0, 70, d.execute_actions):
        batch, states = builder.build([Frame(0, i, i == 0, 0)], states, model)
        assert batch["history_valid"].any().item() == (i > 40)
        loss, metrics, memory = training_step(model, batch, cfg)
        assert torch.isfinite(loss) and not memory.requires_grad
        states[0].memory = memory.float()[0]
    loss.backward()
    assert metrics["history"] > 0 and model.memory_update.gate[-1].weight.grad.abs().sum() > 0
    path = tmp_path / "policy.safetensors"
    save_checkpoint(path, model.state_dict(), cfg, norm)
    other = "rmbench" if benchmark == "robomemarena" else "robomemarena"
    with pytest.raises(ValueError, match="Cannot use"):
        load_checkpoint(path, make_config(other))
    policy, stats = load_checkpoint(path, cfg)
    for k, v in policy.state_dict().items():
        assert torch.equal(v, model.state_dict()[k].bfloat16())
    agent = Policy(policy.float(), Clips(), text, stats, cfg, torch.device("cpu"))
    rgb = {v: np.zeros((32, 32, 3), np.uint8) for v in d.views}
    state = np.zeros(d.state_dim, np.float32)
    for i in range(2):
        agent.observe(rgb, i * d.execute_actions / d.control_frequency)
        result = agent.act("pick", state)
        assert result["execute"].shape == (d.execute_actions, d.action_dim)
        assert torch.isfinite(result["actions"]).all()
        agent.record_action(
            result["execute"][0].numpy(), state, i * d.execute_actions / d.control_frequency
        )
    agent.reset()
    assert agent.memory is None and agent.first_frame is None and not agent.executed


def test_attention_paths():
    mask = generated_mask(torch.ones(1, 2, 2, dtype=torch.bool), 2, 2)[0]
    assert not mask[:2, 2:].any()
    assert not mask[2:4, :2].any()
    assert not mask[4:, :4].any()
    assert not mask[4:6, 6:].any()
    assert mask[6:, 4:].all()


def test_task_streams():
    config = make_config("robomemarena")
    streams = make_streams(config, [dict(task=str(i), length=70) for i in range(26)], 0, 8)
    assert all(f.reset for f in streams.propose()[0])
    streams.commit()
    assert all(f.index == 10 for f in streams.propose()[0])


@pytest.mark.parametrize("benchmark", ["rmbench", "robomemarena"])
def test_cache_round_trip(benchmark, tmp_path, monkeypatch):
    from world_memory.video_cache import VideoCache, VideoCacheWriter

    class Encoder:
        def to(self, device):
            return self

        def encode(self, clip):
            return torch.ones((1, 96, 1 + clip.shape[2] // 4, 2, 2), dtype=torch.bfloat16)

    cfg, _, _ = example(benchmark)
    cfg.data.vae_cache_dir = tmp_path
    store = Store(cfg.data)
    store.frame = lambda *_: torch.zeros(3, 32, 32, dtype=torch.uint8)
    monkeypatch.setattr("world_memory.video_cache.build_visual_codec", lambda _: Encoder())
    identity = {"benchmark": benchmark}
    writer = VideoCacheWriter(cfg, store, "cpu", identity=identity)
    frames = [0, 10, 20, 30, 40]
    for main in [True, False]:
        encoded = writer.get(0, frames, main)
        reader = VideoCache(cfg, store, "cpu", identity=identity)
        assert torch.equal(encoded, reader.get(0, frames, main))
        assert torch.equal(encoded, writer.get(0, frames, main))
        if not main and benchmark == "robomemarena":
            assert not encoded[..., 2:4].any() and encoded[..., 4:].all()
    assert writer.counts == {"hits": 2, "writes": 2, "encoded": 2}
    with pytest.raises(ValueError, match="cache does not match"):
        VideoCache(cfg, store, "cpu", identity={"benchmark": "other"})


def test_download_layout(tmp_path, monkeypatch):
    import world_memory.download as hub

    def fetch(repo, filename, revision):
        source = tmp_path / "assets" / repo / revision / filename
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"model")
        return source

    monkeypatch.setattr(hub, "hf_hub_download", fetch)
    hub.download(["encoders"], tmp_path)
    cfg = make_config("rmbench", assets=tmp_path / "pretrained")

    for path in (
        cfg.codec.checkpoint,
        cfg.codec.phoenix_encoder,
        cfg.codec.csvae_checkpoint,
        cfg.text.checkpoint,
    ):
        assert Path(path).read_bytes() == b"model"
    assert (Path(cfg.text.tokenizer) / "spiece.model").is_file()
    assert set(hub.POLICIES) == {"base", "rmbench", "robomemarena"}


def test_camera_source_switch(tmp_path):
    h5py = pytest.importorskip("h5py")
    from world_memory.data.episodes import EpisodeStore

    episodes = []
    for i in range(2):
        path = tmp_path / f"demo_{i}.hdf5"
        with h5py.File(path, "w") as f:
            f.create_dataset("rgb", data=np.full((2, 10, 10, 3), i, np.uint8))
        episodes.append(
            dict(length=2, views={"head": dict(kind="hdf5", path=str(path), key="rgb")})
        )
    store = EpisodeStore(SimpleNamespace(episodes=episodes), ["head"])
    assert not store.frame(0, 1, "head").any()
    source = store._rgb_file
    assert not store.frame(0, 0, "head").any() and source is store._rgb_file
    assert store.frame(1, 0, "head").all() and not source.id.valid
    store.close()
    assert store._rgb_file is None
