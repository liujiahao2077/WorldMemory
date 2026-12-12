"""Post-training and evaluation for WorldMemory."""

import argparse
import json
import os
from pathlib import Path

BENCHMARKS = ("rmbench", "robomemarena")


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def parser():
    p = argparse.ArgumentParser(prog="worldmemory", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("download", help="Download encoders and checkpoints")
    fetch.add_argument("targets", nargs="+", choices=("encoders", "base", *BENCHMARKS))
    fetch.add_argument("--root", type=Path, default=Path("."))

    def command(name, help):
        sub = commands.add_parser(name, help=help)
        sub.add_argument("benchmark", choices=BENCHMARKS)
        sub.add_argument("--data", type=Path, help="Benchmark data directory")
        if name != "prepare":
            sub.add_argument("--assets", default="pretrained", help="Frozen encoder directory")
        return sub

    prepare = command("prepare", "Index demonstrations and compute normalization statistics")
    prepare.add_argument("--source", required=True, type=Path)
    cache = command("cache", "Encode training clips")
    cache.add_argument("--plan", action="store_true", help="Report window counts and storage")
    train = command("train", "Post-train a WorldMemory checkpoint")
    train.add_argument("--checkpoint", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--batch-size", type=positive, default=4, help="Trajectories per GPU")
    train.add_argument("--steps", type=positive, default=50000)
    train.add_argument("--lr", type=float, default=5e-5)
    train.add_argument("--save-every", type=positive, default=5000)
    train.add_argument("--checkpoint-blocks", action=argparse.BooleanOptionalAction, default=True)
    evaluate = command("eval", "Run benchmark rollouts")
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--episodes", type=Path, help="Evaluation manifest")
    evaluate.add_argument(
        "--episode-index", type=int, action="append", help="Select a zero-based case"
    )
    evaluate.add_argument("--resume", action="store_true")
    evaluate.add_argument("--video", action="store_true")
    return p


def prepare_data(config, source):
    from .data.episodes import EpisodeManifest, EpisodeStore
    from .normalization import prepare_normalization

    if config.benchmark == "rmbench":
        from .prepare_rmbench import training_manifest
    else:
        from .prepare_robomemarena import training_manifest
    path = Path(config.data.manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    training_manifest(source, path)
    manifest = EpisodeManifest(path, verify=False)
    store = EpisodeStore(manifest, config.data.views)
    try:
        prepare_normalization(store, config, config.data.normalization)
    finally:
        store.close()
    print(f"{len(manifest.episodes)} episodes indexed in {path}")


def evaluate_policy(config, args):
    import torch

    from .checkpoints import load_checkpoint
    from .evaluation import evaluate, load_factory, summarize
    from .evaluation_text import instructions, load_features, prepare
    from .identity import atomic_json, sha256
    from .inference import Policy
    from .visual_codec import build_visual_codec

    root = Path(config.data.manifest).parent
    path = args.episodes or root / "evaluation.json"
    if not path.is_file() and not args.episodes and config.benchmark == "robomemarena":
        from .benchmarks.robomemarena import source_root
        from .prepare_robomemarena import evaluation_manifest

        path.parent.mkdir(parents=True, exist_ok=True)
        evaluation_manifest(source_root(), path)
    data = json.loads(path.read_text())
    cases = data["episodes"] if isinstance(data, dict) else data
    if args.episode_index:
        if len(set(args.episode_index)) != len(args.episode_index) or not all(
            0 <= i < len(cases) for i in args.episode_index
        ):
            raise ValueError("Select distinct episode indices in the benchmark")
        cases = [cases[i] for i in args.episode_index]
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if rank >= len(cases):
        return
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    prompts = instructions(data["episodes"] if isinstance(data, dict) else data)
    if not prompts:
        raise ValueError("Every evaluation case needs a language instruction")
    cache = root / "evaluation_text"
    prepare(config, prompts, cache, device)
    features = load_features(config, cache, prompts)
    model, norm = load_checkpoint(args.checkpoint, config, device)
    codec = build_visual_codec(config).to(device)
    policy = Policy(model, codec, features, norm, config, device)
    factory = load_factory(f"world_memory.benchmarks.{config.benchmark}:make_environment")
    identity = {"checkpoint": sha256(args.checkpoint)}
    evaluate(
        policy,
        factory,
        cases,
        args.output,
        identity=identity,
        rank=rank,
        world_size=world,
        resume=args.resume,
        save_video=args.video,
        video_fps=config.data.control_frequency,
        video_views=config.data.views,
    )
    paths = sorted(args.output.glob("episode_*.json"))
    if len(paths) == len(cases):
        rows = sorted(
            (json.loads(p.read_text()) for p in paths), key=lambda r: r["contract"]["index"]
        )
        for index, (row, case) in enumerate(zip(rows, cases, strict=True)):
            contract = row["contract"]
            if (
                contract["index"] != index
                or contract["specification"] != case
                or contract["policy"] != identity
            ):
                raise ValueError(f"Unexpected result for case {index}")
        metrics = summarize(rows, cases)
        atomic_json(args.output / "summary.json", metrics)
        print(json.dumps(metrics, indent=2))


def main():
    from .config import make_config

    args = parser().parse_args()
    if args.command == "download":
        from .download import download

        download(args.targets, args.root)
        return
    config = make_config(args.benchmark, args.data, getattr(args, "assets", "pretrained"))
    if args.command == "prepare":
        prepare_data(config, args.source)
    elif args.command == "cache":
        from .cache_dataset import run

        run(config, plan=args.plan)
    elif args.command == "train":
        from .train import train

        config.model.checkpoint_blocks = args.checkpoint_blocks
        config.train.batch_size = args.batch_size
        config.train.max_steps = args.steps
        config.train.learning_rate = args.lr
        train(config, args.checkpoint, args.output, args.save_every)
    else:
        evaluate_policy(config, args)
