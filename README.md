# ExoIntelligence

When TESS flags a periodic dip in a star’s brightness, which events deserve a closer look? This benchmark ranks signals already identified by the TESS Science Processing Operations Center. It compares models trained on phase-folded light curves, measured transit properties, or both.

## Follow-up on 819 additional stars

A single training star accounted for almost half of the squared residuals in a light-curve view. Scaling each event by its measured transit depth with a noise floor raised CNN average precision from **0.0978 to 0.6325** on the same 819 targets. Diagnostic LightGBM ranked highest at 0.7877. The extra gain from adding diagnostics to the corrected CNN remains uncertain.

See the [paired comparison and replication history](FOLLOWUP.md), or run `python check_followup.py` with NumPy and pandas to verify the saved measurements.

## Original benchmark on fold 9

On 808 unseen stellar targets, **LightGBM flagged 46 events at a calibrated probability of 0.5**. Of those, 28 were known or confirmed planets and 18 were false positives. The model missed 17 of the 45 positives.

## Why average precision?

Only 5.6% of test targets were positive. A classifier rejecting every event would be 94.4% accurate while finding zero planets. Average precision (AP) measures how well each model ranks the positives near the top of the list.

| Model | Average precision | ROC AUC |
| --- | ---: | ---: |
| Constant prevalence | 0.0557 | 0.5000 |
| Physical diagnostic score | 0.0846 | 0.6899 |
| Logistic regression | 0.3128 | 0.8727 |
| LightGBM | **0.6147** | **0.9601** |
| Dual-view CNN | 0.0883 | 0.6977 |
| CNN with diagnostics | 0.2987 | 0.8543 |

![Average precision with target bootstrap intervals](results/plots/average_precision_intervals.png)

Adding diagnostics to the CNN improved AP by 0.2104 (paired 95% interval 0.1160–0.3415). LightGBM still ranked candidates best here. With just 45 positives, its 95% bootstrap interval for AP was wide, from 0.4794 to 0.7757.

The standalone CNN flagged **zero** candidates at the 0.5 threshold. Extreme flux residuals distorted the scaling of its inputs. That made fusion look especially helpful. The follow-up above revisits this comparison on different stars.

## How the sample was built

The [protocol](FROZEN_BENCHMARK_PROTOCOL.md) selects one resolved event per stellar target from single-sector, two-minute observations in sectors 1–67, with periods of 0.5–13.5 days. Unconfirmed candidates were excluded. No catalog classifier scores were used as inputs.

Of 4,822 selected observations, 89 failed preprocessing. The 4,733 remaining targets were split into training (2,183), validation (850), calibration (892) and test (808). Only the training sample was enriched with positives. No target ID, event ID or recorded Gaia ID crosses a split. Missing Gaia IDs still leave some uncertainty about aliases.

The [feature extractor](exointelligence/features.py) measures properties such as transit depth, odd–even differences and centroid movement. The [CNN](exointelligence/neural.py) sees both a full orbital period and a close-up of the transit. The experiment evaluates candidate vetting. It cannot measure how many planets the initial transit search missed.

## Recalculate the scores

Run these commands from the repository root in a virtual environment. The check uses the saved [predictions](results/final_predictions.csv) and [test targets](data/final_features.csv), without downloading telescope data or training any models.

```bash
python -m pip install numpy pandas
python verify_final.py
```

To refit the models on CPU, use a separate working copy. Fitting and evaluation write new files under `results/`, including replacements for the saved predictions. The [configuration](benchmark.json) and prepared arrays in `data/` are included. The original run used Python 3.9.6 on macOS.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fit_development.py
python evaluate_final.py
python verify_final.py
```

For the original FITS products, [restore_raw.py](restore_raw.py) uses the recorded download locations and checksums. They are unnecessary for the two workflows above.

## Project and data credits

ExoIntelligence began as a team project for the ISRO hackathon on Hack2Skill. This repository presents the follow-up candidate-vetting benchmark with revised labels, target-based splits and a separate calibration set.

The [original label table](data/labeled_tces.csv) is from Miguel Martinho and Hamed Valizadegan (2025), [ExoMiner++](https://doi.org/10.5281/zenodo.15466293), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The selections, features and predictions here are derived products. The light curves come from NASA TESS SPOC via [MAST](https://stdatu.stsci.edu/publishing/data-use). NASA’s Science Mission Directorate funds TESS.
