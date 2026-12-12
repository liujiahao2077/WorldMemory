# Benchmark setup

Keep the policy and the simulator in separate Python environments. The policy starts one simulator process per GPU and communicates with it over a local socket. Set the paths below in the shell that runs WorldMemory.

| Benchmark | Training | Evaluation | Controls per decision |
|:--|--:|--:|--:|
| [RMBench](#rmbench) | 9 × 50 demonstrations | 9 × 100 episodes | 32 |
| [RoboMemArena](#robomemarena) | 26 × 100 demonstrations | 26 × 50 episodes | 10 |

## RMBench

Follow the [RMBench installation guide](https://github.com/RoboTwin-Platform/RMBench/tree/7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7#1-installation) for the simulator dependencies, including Vulkan and CuRobo. In a separate shell, install the simulator and assets.

```bash
conda create -n rmbench python=3.10 -y
conda activate rmbench
git clone https://github.com/RoboTwin-Platform/RMBench.git "$HOME/RMBench"
cd "$HOME/RMBench"
git checkout 7d1cdfc7661c273a7a5c5f6126e2d1a7f0a3f4b7
git submodule update --init --recursive XPolicyLab
bash scripts/_install.sh
bash scripts/_download_assets.sh
```

Back in the WorldMemory shell, build the evaluation set once. This selects 100 expert-verified seeds per task. The command resumes from the last screened seed.

```bash
export RMBENCH_ROOT="$HOME/RMBench"
export RMBENCH_PYTHON="$(conda run -n rmbench which python)"

PYTHONPATH="$PWD/src:$PYTHONPATH" "$RMBENCH_PYTHON" \
  -m world_memory.benchmarks.prepare_rmbench_evaluation \
  --benchmark-root "$RMBENCH_ROOT" --output data/rmbench
```

The policy uses a head camera and two wrist cameras and predicts 14 joint and gripper coordinates. The evaluator reports success per task, by memory category and across all nine tasks.

## RoboMemArena

Use the [official evaluator](https://github.com/OpenHelix-Team/RoboMemArena/tree/830a31ae7c08fb99f514843275cd264a2bf36f16/evaluation_benchmark) with its bundled LIBERO fork. The renderer uses EGL. In a separate shell, create a simulator environment.

```bash
git clone https://github.com/OpenHelix-Team/RoboMemArena.git "$HOME/RoboMemArena"
cd "$HOME/RoboMemArena"
git checkout 830a31ae7c08fb99f514843275cd264a2bf36f16
conda create -n robomemarena python=3.10 -y
conda activate robomemarena
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 mujoco==3.3.2 robosuite==1.4.0 gym==0.25.2 \
  bddl==1.0.1 numba==0.60.0 opencv-python==4.10.0.84 \
  easydict PyYAML h5py imageio tqdm termcolor matplotlib==3.8.4 cloudpickle
```

In the WorldMemory shell, set the paths to the simulator.

```bash
export WORLD_MEMORY_ROBOMEMARENA_ROOT="$HOME/RoboMemArena"
export ROBOMEMARENA_PYTHON="$(conda run -n robomemarena which python)"
```

The evaluator builds the episode manifest on first use. It uses seeds 50–99 for each task and reports task success rate (TSR) and stage completion rate (CSR). The policy reads the front and wrist views and predicts seven end-effector and gripper controls.

## Demonstrations

Evaluation uses the simulators and released policies. Download demonstrations only for post-training.

### RMBench data

In the RMBench environment, use the project's download script to fetch [demo_clean](https://huggingface.co/datasets/TianxingChen/RMBench) from Hugging Face.

```bash
cd "$HOME/RMBench"
bash scripts/_download_data.sh
```

From the WorldMemory repository, index the `data/<task>/demo_clean/` directories and compute normalization statistics.

```bash
worldmemory prepare rmbench --source "$RMBENCH_ROOT"
```

### RoboMemArena data

Fetch the [official full trajectories](https://github.com/OpenHelix-Team/RoboMemArena#dataset-structure) from the authors' [ModelScope mirror](https://modelscope.cn/profile/haodong123). The downloader selects only `full_trajectory/` files and verifies their sizes and SHA-256 hashes. Add `--plan` to list the total size before downloading.

```bash
python -m world_memory.download_robomemarena --output data/robomemarena/raw
worldmemory prepare robomemarena --source data/robomemarena/raw
```

The importer reads `**/full_trajectory/*.hdf5` and uses the official prompts from `WORLD_MEMORY_ROBOMEMARENA_ROOT`. A complete LeRobot v3 conversion with `meta/info.json` can also serve as the source.

### Storage

The raw trajectories and the encoded cache are stored separately. Approximate sizes for a complete training split are shown below.

| Training split | Raw HDF5 | Cached tensors |
|:--|--:|--:|
| RMBench | 25 GB | 147 GB |
| RoboMemArena | 1.10 TB | 1.50 TB |

Allow additional space for file headers, indexes and filesystem overhead. `worldmemory prepare` creates the episode manifest and normalization statistics in `data/<benchmark>/`. `worldmemory cache` stores visual latents under `phoenix/`. Repeating the cache command reuses completed clips. Training encodes the instructions on its first run.

For a different storage volume, pass the same `--data` directory to `prepare`, `cache` and `train`. Keep it accessible to every worker. Use `--assets` for a custom encoder directory.

[Return to post-training](../README.md#post-training)
