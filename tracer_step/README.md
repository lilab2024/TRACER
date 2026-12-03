# TRACER — stepwise scripts

Standalone scripts for ACC trajectory anomaly detection and five-run CRIL / CH-GAIL repair. No unified runner is provided.

## Setup

Use Python 3.11 and install `requirements.txt`. In `settings.py`, choose `SCENARIO`: `ba`, `dpa`, `ma`, `pa`, `fa`, or `maa`. MaA applies Gaussian acceleration noise (standard deviation 5) during steps 3600–3899; leader noise remains 0.5.

## Run in order

Run each script separately in your IDE or with `python <filename>`:

1. `01_simulate_normal.py`: save normal ACC (index 1) and leader (index 0).
2. `02_simulate_attack.py`: save the selected attack ACC.
3. `03_trim.py`: discard steps 0–1999; retain original Time.
4. `04_compute_beta.py`: compute normal and attack beta1/beta2/beta3.
5. `05_normal_bounds.py`: min/max over the complete already-trimmed normal trajectory; no second trim.
6. `06_label_anomalies.py`: beta1,2 OR beta3 outside its interval means abnormal. Training rows must be normal and Time < 3600.
7. `07_train_repair.py`: five independently initialized repairs, 60 epochs per GAIL pair, with no explicit training seed and no selection.
8. `08_evaluate.py`: individual metrics and five-run mean/population standard deviation.

For another scenario, change `SCENARIO` and repeat steps 02–08. Step 01 can be reused. Existing files for the same scenario are overwritten; archive outputs before repeating experiments. Do not change settings halfway through the sequence. Each stage reads the preceding stage's saved TXT files automatically.

## Evaluation and inherited conventions

Only abnormal repaired rows with **3600 <= Time <= 3900** are evaluated, matched to the normal ACC by Time. Inclusive endpoints provide 301 possible indices; the actual count depends on the abnormal labels. Normal-labeled rows are not included to force a fixed 300-row window. MAE, RMSE, and percentage MAPE are reported for spacing and speed. MAPE denominator: normal value + 1e-6. Standard deviation: ddof=0. If any of the five results is invalid or has no evaluation rows, aggregate metrics remain empty and are marked incomplete.

Original simulation seed 42 and beta3 minus sign are retained. ACC parameters: [39.12, 0.96, 10, 20, 1.18, 8.9]. Core training and repair functions are unchanged. The inherited repair recurrence uses trimmed normal leader speeds by abnormal-row position, not by Time; it concatenates disjoint abnormal rows and uses leader-minus-follower relative speed internally, while simulation input uses follower-minus-leader. The separate Time-alignment experiment is not applied here.

## Files

`methods/` contains numerical helpers; `simulators/` contains the seven simulation scenarios. Keep both directories. All generated TXT/model files are stored in `outputs/normal/` or `outputs/<scenario>/`. Outputs are excluded by `.gitignore`; no historical results or ZIP files are included.
