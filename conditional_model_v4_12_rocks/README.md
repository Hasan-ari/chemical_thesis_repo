# Train the twelve-rock model

Use the [training notebook](colab_twelve_rocks_train_loro.ipynb) to train
a reference model and 12 leave-one-rock-out (LORO) models for each stage.
A LORO fold excludes one rock from training and validation.

## Train in Colab

1. Put all 12 ZIP files in `My Drive/chemical_thesis_data/newest_usable_data`.
2. Open the training notebook in a new GPU runtime.
3. Run cell 0 after `main` contains the training package.
4. Set `STAGE = "wd_0"` in cell 1.
5. Run cells 1 through 7 in order.
6. Check the 12 rows in `loro_summary.csv` and the four plots.
7. Repeat the procedure with `STAGE = "wd_1e-4"`.
8. Compare the two columns of normalized error in cell 7.

Each stage uses its own reference model. The two stages use the same
`twelve_rocks_v1` cache. The first session builds the cache and checks
each artifact on local disk and Drive. Later sessions copy the cache
from Drive and check it on local disk.

CAUTION: With `DELETE_RAW_AFTER_CACHE = True`, cell 4 removes
`/content/data` only if that cell created it and both checks passed.
The ZIP files stay on Drive.

## Resume a LORO experiment

1. Select the same stage in a new session.
2. Set `REFERENCE_RUN_DIR` to the saved reference directory on Drive.
3. Keep `HELD_OUT_ROCKS = None` to include all 12 rocks.
4. Run the cells in order.
5. Check each `loro_fold_reused=` message.
6. Open the directory from the final Drive copy message.

The notebook copies each complete run to
`My Drive/chemical_thesis_repo/runs/v4_12_rocks`. It also copies
`summary.csv` and `registry.sqlite`. Use one session at a time for this
directory.

To train a subset, set `HELD_OUT_ROCKS = ["Calcite", "Haymana"]`.
The summary includes only the selected rocks. Select all rocks on the
last pass to combine all folds. An interrupted fold starts again.
The driver checks each run against `run_complete.json` and the current
bundle SHA-256 digest. It skips folds without a valid receipt. It selects
the newest fold with matching experiment, dataset, split, model, and
training settings. The reference must use the same bundle and settings
with the all-rock split. Local paths, worker counts, and preprocessing
chunk sizes can change.

## Run the training commands locally

1. Set the three environment variables to local directories.

```sh
export DATA_ROOT=/path/to/raw
export PROCESSED_ROOT=/path/to/processed
export RUN_ROOT=/path/to/runs
```

2. Extract the archives once from the repository root.

```python
import os
import pathlib

from conditional_model_v4_12_rocks import archive_extract

archive_extract.extract_twelve_rock_archives(
    pathlib.Path("/path/to/newest_usable_data"),
    pathlib.Path(os.environ["DATA_ROOT"]),
)
```

3. Prepare and check the cache.
4. Train the reference model.

```sh
pkg=conditional_model_v4_12_rocks
suffix=""
full="$pkg/configs/full_colab_twelve_rocks$suffix.yaml"
loro="$pkg/configs/loro_colab_twelve_rocks$suffix.yaml"
env312/bin/python -m "$pkg.cli.cache" prepare --config "$full"
env312/bin/python -m "$pkg.cli.cache" validate --config "$full" --deep
env312/bin/python -m "$pkg.cli.train" --config "$full"
```

5. Use the path from `run_dir=` for the reference.
6. Run the LORO driver.

```sh
env312/bin/python -m "$pkg.cli.loro" --config "$loro" \
    --reference-run-dir /path/to/reference \
    --existing-folds-dir "$RUN_ROOT"
```

7. Repeat steps 3 through 6 with `suffix="_wd_1e-4"` for weight decay 0.0001.

NOTE: Repeat `--existing-folds-dir` to search multiple directories.
Use `--held-out-rocks Calcite Haymana` to select only those two folds.

## Check the data contract

The v4 model uses 20 scalars and two blocks of 24 mineral values.
The first block contains moles. The second contains areas.
Time adds the 69th input. The model predicts 26 outputs at each time step.
Only training runs set the scaler values.

The first eight templates specify `Hdg(g) 1.1843`. The four field datasets
supply `{H2} 2.0` in the input files. Cache preparation rejects a default
when the file also supplies the value. Missing optional solution scalars
and absent minerals have zero values. The cache rejects negative values
in the 19 outputs that use a logarithm.

NOTE: The v4 cache accepts only `mol_kgw` inputs.
The v1 conversion table for `mg_L` has no entries for `HCO3`, `SO4`,
or `S(6)`.

The cache uses schema version 3 and profile `v4_12_rocks`. The manifest
records the dataset settings, array shapes, and SHA-256 artifact hashes.
Use a new cache name for changed raw data. Keep `rebuild_cache: false`.
Validation can run without the raw files. It cannot detect changes to
those files after preparation.

The runtime uses local read-only arrays under `$PROCESSED_ROOT/.runtime`.
Allow space for the cache, the arrays, and one normalized target file.
Training checks each array against `runtime_manifest.json` before reuse.
Training removes the target file on normal exit, Python exceptions, and
SIGTERM. The next run removes target directories of dead processes.

## Audit the archives locally

The audit reads the ZIP files without extraction. It uses v2 by default.
Use `--schema v4` for the twelve-rock contract. The audit checks raw keys
without the training defaults. Check missing H2 warnings against the
template for each of the first eight rocks.

1. Use Python 3.12 with the repository dependencies.
2. Put the ZIP files in one directory.
3. Use one name per rock, such as `Copy of beypazari.zip` or `beypazari.zip`.
4. Run this command from the repository root.

```sh
env312/bin/python -m conditional_model_v4_12_rocks.cli.preflight \
    --archive-dir "/path/to/newest_usable_data" \
    --output-json preflight_report.json \
    --expected-count 12 --sample-runs 25 --schema v4
```

CAUTION: Each run replaces the report at the specified path.

## Audit the archives in Colab

1. Put the archives in `My Drive/chemical_thesis_data/newest_usable_data`.
2. Open [the audit notebook](colab_preflight_audit.ipynb) in Colab.
3. Run the cells in order after the default branch contains this package.
4. Open `My Drive/chemical_thesis_repo/preflight/preflight_report.json`.

## Check the report

1. Check the archive count and the layout of each archive.
   The audit requires one root with `input/*_Input.txt` and
   `output/*_Output.txt`. It counts `failed/*_Input.txt` separately.
   File suffixes can use either case. Leading zeros are part of the ID.
   Cache preparation rejects overlaps between failed and active IDs.
2. Check all `.phr` findings. The audit flags missing units and units other
   than `mol/kgw`. It keeps the original units and alkalinity lines.
3. Check the sampled keys, minerals, outputs, and warnings.
   The audit flags equal positive amounts or areas for multiple minerals.
   A flag requires inspection. It does not prove a data error.
4. Check the time axes. Each axis must increase strictly.
   The tolerance within an archive is 1e-12 days. The audit compares the
   first valid axis of each recognized archive with exact float64 hashes.
5. Use `--sample-runs all` to check every matched pair before training.

NOTE: The default sample covers up to 25 evenly spaced IDs in natural order.
The inventory and template scan always cover the entire archive.
Compressed bytes give the ZIP file size. Uncompressed bytes exclude
`__MACOSX` and `.DS_Store` files.
