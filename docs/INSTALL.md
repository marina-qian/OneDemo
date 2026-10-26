# Install the MetaWorld reproduction environment

OneDemo's MetaWorld reproduction uses Linux x86_64 and Python 3.10.20. Run the commands below from the repository root. Use a new environment so other robotics installations cannot change the dependency versions.

## Create and install the environment

Install Conda and Git first. For headless rendering, the machine also needs working OpenGL/EGL libraries and a compatible NVIDIA driver. On Ubuntu, the usual system libraries can be installed with:

```bash
sudo apt-get install git libgl1 libegl1 libglfw3 libosmesa6
```

Create the environment, activate it, and install OneDemo:

```bash
conda env create -f environment-metaworld.yml
conda activate onedemo-metaworld
bash scripts/setup_metaworld.sh
```

The setup script installs the reproduced PyTorch CUDA 12.8 build, then OneDemo in editable mode with the MetaWorld and tracking extras. It uses `requirements/metaworld-constraints.txt` to pin the runtime dependency closure, including transitive dependencies. Git and package downloads require network access. The CUDA-enabled PyTorch dependencies require several GB of disk space. The PyTorch wheel supplies its CUDA runtime; GPU use still requires a compatible host driver.

The supported reproduction versions are:

| Component | Version |
| --- | --- |
| Python | 3.10.20 |
| NumPy | 1.23.3 |
| PyTorch | 2.7.1+cu128 |
| MuJoCo | 3.3.0 |
| Gymnasium | 1.3.0 |
| SciPy | 1.10.1 |
| Matplotlib | 3.7.5 |
| ImageIO / FFmpeg plugin | 2.36.1 / 0.6.0 |
| SwanLab | 0.7.20 |

Only the Python package dependencies needed by OneDemo are carried over. MimicGen, DexMimicGen, robosuite, and robomimic are not needed for this MetaWorld workflow.

## MetaWorld revision and patches

MetaWorld is installed directly from [Farama Foundation's repository](https://github.com/Farama-Foundation/Metaworld/tree/59fc34d7768af9785e4688c3e1db671424f4a6c3) at commit `59fc34d7768af9785e4688c3e1db671424f4a6c3` (distribution version 3.1.1). The checkout used for reproduction had no local changes; no external MetaWorld patch is required. The revision and patch list are recorded in `requirements/metaworld-source.json`.

OneDemo's replay adaptations, including fresh seeded initializations, control modes, and interpolation between phases, live in `onedemo/backends/metaworld/replay.py`. Keep that implementation and the task configs when reproducing the experiments.

## Verify installation

The setup script checks pinned versions, MetaWorld's source commit, and one environment reset and simulation step. Run those checks again with:

```bash
python scripts/verify_metaworld_install.py --smoke
python -m unittest discover -s tests -v
python -m onedemo.backends.metaworld.train --help
python -m onedemo.backends.metaworld.evaluate --help
```

Check headless rendering separately on an EGL-capable machine:

```bash
MUJOCO_GL=egl python scripts/verify_metaworld_install.py --render
```

For software rendering on a machine with OSMesa installed, use `MUJOCO_GL=osmesa` instead. Rendering is needed for reference videos, but not for training without videos. Reference selection supports `--no-video`.

## Run a small workflow

Generate the default least-motion reference, then train one short run with tracking disabled:

```bash
bash scripts/generate_metaworld_references.sh pick-place-v3 --no-video
bash scripts/train_metaworld.sh pick-place-v3 --seeds 0 --num-updates 1 --episodes-per-update 2 --num-workers 1 --eval-episodes 2 --no-track --output-dir runs/install_smoke
```

Reference generation evaluates 50 scripted candidates by default. The short training command deliberately overrides the experiment budget. For the complete experiment settings, use the task configs without those budget overrides:

```bash
bash scripts/generate_metaworld_references.sh all
bash scripts/train_metaworld.sh all --no-track
bash scripts/aggregate_metaworld_results.sh
```

The default training configs use 32 worker processes. Adjust `--num-workers` for the available CPUs. Omit `--no-track` after configuring SwanLab if online experiment tracking is wanted. Keep the checkout available: the workflow scripts and `train_configs/` are repository files, and installation is editable.

For checkpoint evaluation, resuming, the seed protocol, and aggregation, see the [reproduction guide](REPRODUCING.md).
