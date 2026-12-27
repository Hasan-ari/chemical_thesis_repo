# Audit the twelve rock archives

The audit reads ZIP files in place. It compares sampled runs with the v2
feature lists. It does not extract files, convert units, or train a model.

## Run locally

1. Use Python 3.12 with the repository dependencies.
2. Put the ZIP files in one directory.
3. Use one name per rock, such as `Copy of beypazari.zip` or `beypazari.zip`.
4. Run this command from the repository root.

```sh
env312/bin/python -m conditional_model_v4_12_rocks.cli.preflight \
    --archive-dir "/path/to/newest_usable_data" \
    --output-json preflight_report.json \
    --expected-count 12 --sample-runs 25
```

CAUTION: Each run replaces the report at the specified path.

## Run in Colab

1. Put the archives in `My Drive/chemical_thesis_data/newest_usable_data`.
2. Open [the audit notebook](colab_preflight_audit.ipynb) in Colab.
3. Run the cells in order after the default branch contains this package.
4. Open `My Drive/chemical_thesis_repo/preflight/preflight_report.json`.

## Check the report

1. Check the archive count and the layout of each archive.
   The audit requires one root with `input/*_Input.txt` and
   `output/*_Output.txt`. It counts `failed/*_Input.txt` separately.
   A failed ID can also have a matched pair.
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
