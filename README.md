<div align="center">

# WorldMemory (Phoenix-Mem)
### Unifying Recall and Prediction in World Action Models

[Paper](https://arxiv.org/abs/2612.18403) &nbsp; · &nbsp; [Project page](https://liujiahao2077.github.io/WorldMemory.github.io/) &nbsp; · &nbsp; [Hugging Face](https://huggingface.co/liujiahao2077/WorldMemory) &nbsp; · &nbsp; [Evaluation](#evaluation) &nbsp; · &nbsp; [Post-training](#post-training) &nbsp; · &nbsp; [Citation](#citation)

</div>

WorldMemory gives a world action model a persistent memory. As the robot acts, the World DiT updates 128 memory tokens at each observation. During training, the same transformer recalls earlier observations and predicts future scenes. At inference, the robot uses its memory to act without replaying past frames or running recall queries.

<img src="docs/framework.png" alt="WorldMemory architecture, recurrent updates along a trajectory, and attention masks for training and inference" width="100%">

## Checkpoints

| Checkpoint | Use | Paper results |
|:--|:--|:--|
| [`worldmemory-base.safetensors`](https://huggingface.co/liujiahao2077/WorldMemory/resolve/main/worldmemory-base.safetensors?download=true) | Memory pretraining on InternData-A1 | Initialization for both benchmarks |
| [`worldmemory-rmbench.safetensors`](https://huggingface.co/liujiahao2077/WorldMemory/resolve/main/worldmemory-rmbench.safetensors?download=true) | RMBench · 9 tasks | **86.67%** success |
| [`worldmemory-robomemarena.safetensors`](https://huggingface.co/liujiahao2077/WorldMemory/resolve/main/worldmemory-robomemarena.safetensors?download=true) | RoboMemArena · 26 tasks | **82.46%** TSR · **90.83%** CSR |

Each 12.11 GB file contains a complete BF16 model. The two benchmark policies include their action and state normalization statistics. All three models share the same frozen visual and text encoders.

## Installation

Use Linux with an NVIDIA GPU that supports BF16. Install a [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) for your driver.

```bash
git clone https://github.com/liujiahao2077/WorldMemory.git
cd WorldMemory
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[train]"
```

Download the encoders once and select the policy you need. The downloader links the encoders from the Hugging Face cache into `pretrained/` and verifies the SHA-256 of each policy in `checkpoints/`.

```bash
worldmemory download encoders rmbench
worldmemory download robomemarena
```

## Evaluation

Follow the [simulator setup](docs/benchmarks.md) for your benchmark. Run these commands from the repository root with the WorldMemory environment active.

```bash
worldmemory eval rmbench \
  --checkpoint checkpoints/worldmemory-rmbench.safetensors \
  --output runs/rmbench-eval

worldmemory eval robomemarena \
  --checkpoint checkpoints/worldmemory-robomemarena.safetensors \
  --output runs/robomemarena-eval
```

Use `--episode-index 0 --video` with a separate output directory to record a single rollout. A full run covers 900 RMBench episodes or 1,300 RoboMemArena episodes. Each episode produces a JSON result. `summary.json` reports aggregate and per-task scores. Pass `--resume` to continue an interrupted run.

To distribute episodes across GPUs, replace `worldmemory eval` with `torchrun --standalone --nproc-per-node=8 -m world_memory eval`.

## Post-training

Download demonstrations from the benchmark authors and [prepare the training split](docs/benchmarks.md#demonstrations).

| Benchmark | Official data | Split |
|:--|:--|:--|
| RMBench | [Hugging Face](https://huggingface.co/datasets/TianxingChen/RMBench) | 9 tasks × 50 demonstrations |
| RoboMemArena | [Full trajectories](https://github.com/OpenHelix-Team/RoboMemArena#dataset-structure) · [ModelScope](https://modelscope.cn/profile/haodong123) | 26 tasks × 100 demonstrations |

Set `benchmark` to `rmbench` or `robomemarena`. Use `--plan` to estimate storage before encoding.

```bash
benchmark=rmbench
worldmemory download encoders base
worldmemory cache "$benchmark" --plan
torchrun --standalone --nproc-per-node=8 -m world_memory cache "$benchmark"
torchrun --standalone --nproc-per-node=8 -m world_memory train "$benchmark" \
  --checkpoint checkpoints/worldmemory-base.safetensors \
  --output "runs/$benchmark-train" \
  --batch-size 4 --lr 5e-5 --steps 50000 --checkpoint-blocks
```

Training processes each trajectory in order. Memory carries over between decisions and resets at the next episode. The trainer uses BF16, AdamW, ZeRO-1 and a cosine schedule with 5% warmup. `--batch-size` sets the number of trajectories per GPU. Use a new output directory for each run.

The trainer writes a policy every 5,000 steps and at the final step. Evaluate a saved policy by passing its path to `worldmemory eval`.

## Citation

```bibtex
@misc{liu2026worldmemoryunifyingrecallprediction,
      title={WorldMemory: Unifying Recall and Prediction in World Action Models},
      author={Jiahao Liu and Yupeng Zheng and Chaoyue Li and Yuhang Zheng and Zhongpu Xia and Haoran Li and Dongbin Zhao},
      year={2026},
      eprint={2612.18403},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.18403},
}
```

## Acknowledgments

We thank the Phoenix team at Anyverse Dynamics for open-sourcing [Phoenix-MWA](https://github.com/Anyverse-Dynamics/Phoenix-MWA) and the [visual encoders](https://huggingface.co/OpenPhoenix/Phoenix-Encoders) used in WorldMemory.

We also thank the [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) team for the VAE and UMT5 encoder, and the [RMBench](https://github.com/RoboTwin-Platform/RMBench) and [RoboMemArena](https://github.com/OpenHelix-Team/RoboMemArena) teams for their simulators and demonstrations.

The code is released under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party components.
