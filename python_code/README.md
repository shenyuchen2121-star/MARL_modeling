# Trust game figure code

The twelve Python entry points correspond to the five main figures and the seven supplementary figures. Each figure has its own top-level Python file. Open that file for the figure's panels, analysis choices and plotting sequence. Run it from this directory to generate PDF, PNG and SVG.

- `assets/<figure>/` contains resources used by one figure, such as its layout or fixed random draws. The eighteen public M18 sensitivity tables for Supplementary Figure 5 are stored together in one ZIP file.
- `shared/m18/` contains the public M18 protocol, regression and panel routines used across M18 figures. `shared/marl/` contains the recurrent model, optimizer, untrained initializer and common readouts.
- `shared/clinical/` contains the cohort, forecast and plotting routines shared by clinical figures. `shared/simulation/` contains the repeated-game generator and routines shared by the simulation figures. These are importable modules; the figure entry points are listed below.
- The only participant observations distributed here are from the public M18 study.

| Figure | Entry point | Analysis and inputs |
|---|---|---|
| Main 1 | `main_figure_1.py` | Public M18 investments and ratings. GRU fits, correlations, group separation and PLS predictions. |
| Main 2 | `main_figure_2.py` | Private K08, K05 and T06 records. Forecasts of coax and repair, and responses to repayment. |
| Main 3 | `main_figure_3.py` | Private D14 records. Same- and cross-group forecasts and split-level fitted indices. |
| Main 4 | `main_figure_4.py` | Roles and partners. External group summaries and matched individual model indices reproduce the figure. A refit uses private D14, K08 and computer-investor trustee records. |
| Main 5 | `main_figure_5.py` | Simulated investor and trustee games, round-level sensitivity and Fisher separation. |
| Supplementary 1 | `supplementary_figure_1.py` | K08 models applied to ADHD, ASD and MDD trustees in K10. Requires private observations. |
| Supplementary 2 | `supplementary_figure_2.py` | Main 1 analyses with a tanh RNN. |
| Supplementary 3 | `supplementary_figure_3.py` | The two M18 ratings predicted using six behavioral indices. |
| Supplementary 4 | `supplementary_figure_4.py` | Three settings each for ridge, PLS and ordinal regression. |
| Supplementary 5 | `supplementary_figure_5.py` | Six rows in manuscript order: A2C weight, scalar penalty weight, network penalty weight, A2C rollouts, simulated trustee trajectories and Adam updates. Each row compares three settings for both ratings. |
| Supplementary 6 | `supplementary_figure_6.py` | Fisher separation across games with 10, 30 or 50 rounds per stage. |
| Supplementary 7 | `supplementary_figure_7.py` | Three-stage games represented by 29 neural versus 12 behavioral indices. |

## Run a figure

Use a Python environment with the dependencies listed in `requirements.txt`. The network figures use Times New Roman. Main Figure 1 uses Edge and Supplementary Figure 2 uses Chrome to print vector panels. Both can use Playwright Chromium when the corresponding browser is unavailable. Training on CUDA requires a compatible PyTorch installation. By default, private analyses write their outputs beside their external input. Use `--output-dir` to choose a different location.

```powershell
python -m pip install -r requirements.txt
# Install Chromium if the local browser used by a network figure is unavailable.
python -m playwright install chromium
python main_figure_1.py --output-dir ./outputs
python supplementary_figure_5.py --output-dir ./outputs
python main_figure_4.py --private-dir "D:/private/roles" --output-dir "D:/private/outputs"
python main_figure_5.py --simulation-data "D:/private/simulated.npz" --output-dir "D:/private/outputs"
```

The M18 entries use the included fitted tables by default. Add `--retrain` to refit participant models. M18 investments and ratings were observed; trustee returns were simulated from the experimental protocol. For Main 1m,n the same six predictors (N1, N3, N5, N9, N11 and N12) enter four-component PLS for both ratings.

## Private clinical inputs

Keep the authorized `canonical_records.json` outside this directory. The optional converter reads sheets 1–6 of the original clinical workbook and preserves the record IDs, order, labels and observed transfers. This package excludes raw clinical observations. Use external locations for private caches, fitted checkpoints and generated clinical outputs. The latter may include record-level tables.

```powershell
python shared/prepare_private_inputs.py --workbook "D:/private/data.xlsx" --output "D:/private/clinical.json"
python main_figure_2.py --data "D:/private/clinical.json" --cache "D:/private/model-cache" --output-dir "D:/private/outputs"
python main_figure_3.py --data "D:/private/clinical.json" --cache "D:/private/model-cache" --output-dir "D:/private/outputs"
python supplementary_figure_1.py --data "D:/private/clinical.json" --cache "D:/private/model-cache" --output-dir "D:/private/outputs"
python main_figure_4.py --private-dir "D:/private/roles" --records "D:/private/clinical.json" --work-dir "D:/private/role-models" --output-dir "D:/private/outputs" --device cpu
```

Main 2d uses split seed 323 and two blocks of 500 updates. Main 3a uses split 589, panel b uses split 605 with a 3:2 train-to-test ratio, and panels c–h summarize 100 fixed 80:20 partitions. These repeated fits contribute to the reported statistics. The untrained initial weights and CPU RNG state are in `shared/marl`. The fixed uniform random draws for Main 3 are in `assets/main_figure_3`. An optional `--checkpoint-map` lets the clinical entries reuse authorized fitted checkpoints. The accepted keys and checks are in `shared/clinical/study.py`.

## Role and simulation analyses

Main 4a–d use subset-level model fits and observed subset-level mean payoffs. D14 and K08 use disjoint partitions and the small computer-investor cohort uses leave-one-out fits. Main 4e,f use separate record-level fits. The FDA axis in each setting is estimated from 15 matched records, then reused across 56 subsets of 13. These are fitted-data separation measures. Supply the authorized `group_readouts.csv` and `matched_model_indices.csv` in the directory passed to `--private-dir`. To refit the models, supply `group_memberships.json` there as well and pass `--records` and `--work-dir`.

Main 5 and Supplementary 6–7 read a simulation archive supplied separately via `--simulation-data`. Its BPD and HC labels refer to simulated agents. To regenerate the archive, supply the authorized generator weights, study protocol and subset definitions from external storage. The full rebuild refits the simulated participants. To check just the actions, add `--trajectories-only`. Plotting requires an archive containing the fitted neural indices.

```powershell
python -m shared.simulation.rebuild --weights "D:/private/generator_weights" --protocol "D:/private/protocol.json" --output "D:/private/simulated.npz" --work-dir "D:/private/simulation-fits" --device cpu
python main_figure_5.py --simulation-data "D:/private/simulated.npz" --output-dir "D:/private/outputs"
python supplementary_figure_6.py --simulation-data "D:/private/simulated.npz" --output-dir "D:/private/outputs"
python supplementary_figure_7.py --simulation-data "D:/private/simulated.npz" --output-dir "D:/private/outputs"
```

For an end-to-end refit of the generator weights and baselines, first run `python -m shared.simulation.refit_generators --protocol "D:/private/protocol.json" --data "D:/private/clinical.json" --output-dir "D:/private/generators" --device cpu`, then pass `--weights "D:/private/generators"` to the rebuild command.

Use `--help` on any figure entry point for its options.
