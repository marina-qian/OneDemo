# DexMimicGen single-demo reference extracts

Each HDF5 file contains exactly the original demo used by the corresponding
Option-PPO checkpoint. Original demo IDs are preserved. The full episode is
copied, including images, actions, states, datagen_info, object poses, and
controller/environment metadata. Dataset totals are corrected to the subset.
Array values and episode attributes are unchanged. No nearest-neighbor
selection or source manifest is needed at runtime.

`provenance.json` records the effective demo ID, checkpoint hash, local source
filename, corresponding file in the official generated dataset,
matching generated dataset, and verification result. `SHA256SUMS` verifies the
extracted files. This is provenance, not a runtime selection configuration.

From the OneDemo repository root:

```bash
export DATASET_ROOT="$PWD/data/dexmimicgen/references"
python scripts/verify_dexmimicgen_install.py --dataset-root "$DATASET_ROOT"
bash scripts/train_dexmimicgen.sh threading --seeds 1 --dry-run
```

These are reference inputs, not the 1,000-episode generated training datasets.
The full interfaced source datasets are no longer needed to run OneDemo with
these references. Simulator packages and their assets remain dependencies.
Stored MuJoCo XML/metadata are copied verbatim, including original asset paths;
OneDemo builds the installed simulator from environment metadata and does not
load that stored XML for reference training.

## Data license and attribution

Source: the nine task files under [DexMimicGen generated datasets](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/tree/main/generated)
by the DexMimicGen authors (Zhenyu Jiang, Yuqi Xie, Kevin Lin, Zhenjia Xu,
Weikang Wan, Ajay Mandlekar, Linxi Fan, and Yuke Zhu).
Paper: [DexMimicGen: Automated Data Generation for Bimanual Dexterous Manipulation
via Imitation Learning](https://arxiv.org/abs/2410.24185), ICRA 2025.

OneDemo modifications: the selected trajectories were annotated with replay
interfaces and extracted into one-demo subsets. Original episode arrays and
attributes in the interfaced source files are preserved; dataset-level totals
were corrected for the subsets.

This reference bundle follows the official [dataset card's CC BY-NC-SA 4.0
designation](https://huggingface.co/datasets/MimicGen/dexmimicgen_datasets/blob/main/README.md).
OneDemo's interface annotations and subset packaging are also shared under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The [DexMimicGen GitHub README](https://github.com/NVlabs/dexmimicgen#license)
instead says CC BY 4.0 for datasets; we use the dataset-specific card's more
restrictive terms for this bundle. OneDemo's code license does not apply to
these HDF5 files. Preserve this notice and identify the modifications above
when redistributing them.
