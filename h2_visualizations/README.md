# H2 visualizations

This work stream draws the H2 trajectory and the H2 loss of the eight rocks.
It uses the preprocessed RunTable cache of all 55,122 runs. It does not
train or run a model.

## Make the figures

1. Go to the repository root.
2. Run `env312/bin/python -m h2_visualizations.make_figures`.
3. Find the output files in `h2_visualizations/figures/`.

NOTE: The script checks the cache fingerprint. If the raw files changed, it
stops with `CacheMismatchError`. It does not rebuild the cache.

## Output files

| File | Content |
|---|---|
| `1_h2_relative_change_by_rock.png` | H2 change from t=0.6 days, in percent. One panel for each rock. |
| `2_h2_amount_by_rock.png` | H2 gas amount, in mol. One panel for each rock. |
| `3_h2_loss_by_rock.png` | Absolute loss (mol) and relative loss (%) for each rock. Box plots, log scale. |
| `h2_loss_summary.csv` | Run counts, medians and quartiles for each rock. |

Each trajectory panel shows the median of the runs as a line. It shows the
10th-90th and the 25th-75th percentiles of the runs as bands.

## Loss definition

The definition follows
`conditional_input_optimization/docs/h2_loss_metrics.md`:

- absolute loss = H2(0.6 days) - H2(180 days), in mol
- relative loss = absolute loss / H2(0.6 days) x 100, in percent

H2 is 0 at t=0 in all runs, so the start is t=0.6 days.

The figures and the summary use only the runs with H2(0.6 days) >= 1e-6 mol.
The other 456 runs have almost no H2. The limit is in
`configs/h2_visualizations.yaml`.

NOTE: The median table in step 7 of `h2_loss_metrics.md` uses all runs with
a start above 0. Thus its Sandstone and Quartzite_schist medians (6.32 % and
3.12 %) are larger than the medians here (6.04 % and 3.04 %).

## Files

| File | Job |
|---|---|
| `config.py` | Reads and checks the YAML config. |
| `cache_source.py` | Reads one feature from the RunTable cache (Adapter). |
| `h2_data.py` | Computes the losses, the bands and the summary. Pure functions. |
| `h2_figures.py` | Draws the PNG files. |
| `make_figures.py` | Runs the full pipeline (Facade). |
