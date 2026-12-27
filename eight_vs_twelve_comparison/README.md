# Compare the eight-rock and twelve-rock models

The v2 model uses 57 conditions. The v4 model uses 68 conditions.
Seven new minerals add 14 channels for moles and areas.
The scalar count decreases by three.
One time channel gives 58 inputs in v2 and 69 in v4.
Both models use 26 outputs.

## Generate the comparison

1. Open the repository root.
2. Run the command in the project environment.

   ```sh
   env312/bin/python -m eight_vs_twelve_comparison.make_figures
   ```

3. Open the [figures](figures/) directory.

The command writes four PNG files at 180 dpi.
They show the channel counts, mineral coverage, scalar sources, and run counts.
The fourth figure also shows the archive sizes in decimal GB.

The [CSV](figures/comparison_summary.csv) contains one row per rock.
The columns without a version prefix describe v4.
A vertical bar separates names in each list.
An empty v2 cell means that v2 has no dataset for that rock.
The [JSON](figures/comparison_summary.json) includes the totals and scalar keys.

## Check the data sources

- The model contracts in `conditional_model_v1.data` and
  `conditional_model_v4_12_rocks.contracts` supply the feature names.
- The [v2 settings][v2] and [v4 settings][v4] supply the solution units.
  The v2 loader uses mol/kgw when the settings omit the unit.
  The v4 settings supply H2 = 1.1843 for the eight shared rocks.
  The four field datasets supply H2 = 2.0 in the input files.
- The [H2 summary][counts] supplies the v2 count of 55,122 runs.
  The comparison uses `n_runs` before the H2 loss filter.
- The [archive snapshot](data/v4_preflight_summary.yaml) records the results of
  `preflight_report.json` and `preflight_deep_peek.json` for 12 Drive archives.
  The matrices show the sampled v4 input keys.
  The archive sizes come from the audit.

A matched run has an input file and an output file with the same run ID.
The audit confirms 46,688 matches for the eight shared rocks.
For each new field rock, the estimate equals 10,000 minus the failed run count.
The four estimates sum to 39,132.
The v4 total of approximately 85,820 includes these estimates.
Hatching and the label `est.` identify these counts.

## Use the v4 cache after Colab training

1. Get `manifest.json` from the complete v4 cache for the same 12 archives.
2. Replace the example path in the command with the path to that file.
3. Run the command from the repository root.

   ```sh
   env312/bin/python -m eight_vs_twelve_comparison.make_figures \
       --v4-manifest /path/to/manifest.json \
       --output-dir eight_vs_twelve_comparison/figures
   ```

4. Check that `v4_total_kind` in the JSON file is `confirmed`.

The command reads `counts.matched` and `counts.failed` by rock name.
It rejects incomplete inventories and datasets with a run limit.
The archive sizes and feature lists still come from the audit.
Use a different output directory to keep the earlier figures.

[v2]: ../configs/conditional_model_v1/full_colab_eight_rocks.yaml
[v4]: ../conditional_model_v4_12_rocks/configs/full_colab_twelve_rocks.yaml
[counts]: ../h2_visualizations/figures/h2_loss_summary.csv
