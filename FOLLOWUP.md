# Does a change of scale help the CNN?

In the original model, a single star contributed 44.7% of squared flux residuals in the global view. In the local view the largest contribution was 49.1%. A standard deviation computed across every occupied training bin gave divisors of 0.37981 and 0.48649. The median absolute training depth was 0.00605. The signal was still present in the stored data, but the numerical range made it hard to train the network.

[The new transform](exointelligence/scaling.py) scales both views of a target by the larger of absolute measured depth, a robust estimate of noise in the outer half of the local view, and 0.000001. Each event is independent. The transform preserves signs and occupancy masks, zeros gaps and clips scaled flux at ±5. Clipping affected 0.62% of occupied global bins and 1.86% of local bins in training. This comparison changes scaling, clipping and the noise floor together. The corrected CNN uses measured depth in preprocessing, so it already has some physical information before fusion.

## Which stars were eligible?

Of 100 earlier pilot targets, 20 were in fold 8. I excluded all pilot targets before selecting one event per target with the original eligibility rules. There were 840 candidates. Two pairs were too close on the sky, leaving 836. The prior availability check found no sector 15 two-minute light curve for TIC 277566482. The object also returned HTTP 404 on replication. I kept this exclusion fixed and made no substitutions.

The remaining 835 products passed FITS checksum, target, sector, cadence and timing checks. During replication the sector manifests were intermittently unavailable. The download code reconstructs the same product names from the original sector-specific URLs and validates each file before extracting features. The catalog checks cover target ID, event ID, available Gaia and 2MASS IDs, nearby coordinates and TIC duplicates. Missing identifiers leave some residual alias uncertainty.

A further 16 events failed the predeclared coverage checks. The scored set contains 819 stars, 49 positives and 770 negatives.

## Results

| Model | Validation AP | Fold 8 AP | ROC AUC | True positives | False positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original CNN | 0.1120 | 0.0978 | 0.7275 | 0 | 2 |
| Scaled CNN | 0.6607 | 0.6325 | 0.9665 | 35 | 28 |
| Original fusion | 0.4230 | 0.3477 | 0.9160 | 10 | 27 |
| Scaled fusion | 0.8128 | 0.6887 | 0.9760 | 36 | 26 |
| LightGBM on scaled flux | 0.6590 | 0.7368 | 0.9662 | 29 | 21 |
| LightGBM on diagnostics | 0.7788 | 0.7877 | 0.9830 | 38 | 22 |

![Comparison of the same models on fold 8](results/followup/fold8.png)

On the same 819 stars, including 49 positives, the **CNN gained +0.5347 [0.4154, 0.6630] AP** (paired 95% interval). Validation selected 36 epochs for both CNNs in this replication. At 12 epochs the change was +0.4865 [0.3597, 0.6196].

The fusion gain was +0.2498 [0.1688, 0.3614] with the original inputs and +0.0562 [-0.0411, 0.1605] after scaling. The corrected comparison leaves the extra value of the measured diagnostics uncertain. Fusion ranked first on validation, and diagnostic LightGBM led on fold 8. Fusion minus diagnostic LightGBM was -0.0990 [-0.2283, 0.0468]. The tree is a strong baseline. Its rank alone cannot establish a general advantage.

Training used 2,183 targets, validation 850 and calibration 892. The same architecture, three seeds, batch size, optimizer and epoch choices were used for both CNNs. The table reports validation-selected models and counts at calibrated probability 0.5. Bootstrap intervals use 2,000 paired, class-stratified draws of the same stars, conditioning on fitted models and the observed class counts. Secondary comparisons are exploratory.

## What can be claimed?

The analysis concerns ranking already flagged TESS events. It cannot estimate blind transit-search completeness or confirm planets. This is a second fold from the same catalog and uses publicly accessible labels. Both fold 8 and fold 9 are spent for future testing. The [replication plan](FOLLOWUP_PROTOCOL.md) records the analysis history and the availability exception.

The first follow-up recorded CNN AP of 0.1140 before and 0.6408 after the change. Its temporary files were lost during a workspace reset. The tables here use the fully rebuilt run, with one PyTorch CPU thread and explicit local wing boundaries. The original preprocessing selected 12 epochs in the earlier run and 36 in this one. Results differ slightly and the cause has not been isolated. These runs share the same follow-up targets and count as one evaluation population. No result was selected from the two runs based on test performance.

## Reproduction

Run `python check_followup.py` with NumPy and pandas to verify the original training inputs, target accounting, saved scores and paired intervals. The accompanying [predictions](results/followup/scores.csv), [exclusions](results/followup/exclusions.csv), [training record](results/followup/training.json) and [metrics](results/followup/metrics.json) provide the underlying measurements.

To retrain, use a separate copy with Python 3.12. The commands below overwrite follow-up results in that copy. The older release has its own requirements.

```bash
python -m pip install -r requirements-followup.txt
python -m unittest discover -s tests -v
python train_repair.py
python score_reserve.py
python check_followup.py
python plot_followup.py
```

To rebuild photometry from the archived selection, run `python reserve8.py --fetch-only` before scoring. To also query the TIC and redo alias screening, run `python reserve8.py` instead. Allow several GB of free space. Upstream catalog records may change. Compare the results to the [product hashes](results/followup/products.csv) in an untouched copy. Only load locally trained checkpoint files. No model checkpoints or raw FITS are distributed.
