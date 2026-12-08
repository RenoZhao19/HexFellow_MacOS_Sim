# NEXT hardware ablation: tracking error and joint versus separate arms

**Data:** recorded on the real robot, not simulated. `next_varied_v4_hardware_replay`
has 10 episodes of about 62.5 s at 100 Hz in native POSITION mode, with no contact.

**Factors:** tracking error (TE, `q_cmd − q`) as a network input, off or on; and one
LSTM for both arms (joint) or one per arm (separate). Joint (wide) is a joint network
with about as many parameters as the two separate ones.

## Findings

- Separate arms predict free-motion torque better than a joint network, and extra
  parameters do not close the gap.
- TE cuts the free-motion error by about 75–85%, but mostly by learning the firmware's
  control law. In the counterfactual contact test the model then also predicts most of
  an external torque on J1–J4, leaving only 31–38% of it in the residual.
- Without TE the external torque stays in the residual, but the error is close to that
  of always predicting the mean torque.
- Free-motion RMSE alone is therefore not a basis for choosing a contact estimator.

## Results

Five-fold cross-validation with three seeds: mean ± standard deviation over the seeds.

| Arms | TE | Parameters | Free-motion RMSE (Nm) | J1–J4 external-torque gain † | RMSE estimating 2 Nm on J1–J4 (Nm) † | False response of the other arm (Nm) † |
|---|---|---:|---:|---:|---:|---:|
| Joint | off | 249,614 | 0.886 ± 0.019 | 1.03 | 1.21 | 0.15 |
| Joint (wide) | off | 480,782 | 0.889 ± 0.021 | 1.02 | 1.21 | 0.15 |
| Separate | off | 481,294 | 0.823 ± 0.022 | 1.05 | 1.21 | 0 |
| Joint | on | 256,782 | 0.224 ± 0.006 | 0.38 | 1.39 | 0.11 |
| Joint (wide) | on | 491,086 | 0.221 ± 0.004 | 0.38 | 1.38 | 0.11 |
| Separate | on | 488,462 | **0.130 ± 0.002** | 0.31 | 1.48 | 0 |
| *Reference: mean training torque* | – | – | 0.954 | – | – | – |
| *Reference: linear PD law per joint* | on | 42 | **0.078** | – | – | – |

† **Counterfactual, not measured contact**; see [Method](#method). A gain of 1 leaves the
whole external torque in the residual; 0 means the model predicts all of it. The other
arm's false response is zero by construction for separate arms.

![Free-motion RMSE and external-torque gain](ablation_main.png)

## Ablation 1: tracking error

- Adding TE lowers the RMSE of every episode, by 0.66 Nm (joint) and 0.69 Nm (separate)
  on average.
- Most of that is the firmware control law. Fitting `tau = Kp·e + Kd·dq + c` per joint
  gives a held-out R² of 0.97–0.996 on J1–J4 and an RMSE of 0.078 Nm over all 14 joints,
  lower than every LSTM here.
- The control law also holds in contact, so the model predicts the external torque too.
  With the assumed Kp changed by ±30%, the gain is 0.07–0.49 with TE and 1.01–1.09
  without (saved models of the manifest split).
- Without TE the external torque is kept, but estimates of 2 Nm on J1–J4 are off by
  about 1.2 Nm.
- In the simulated factorial experiment TE also hid external torque, but did not improve
  free motion. A possible reason is that the simulated joints lack this much static
  friction.

Static friction shows in episode 002, left J1. At the same commanded 1.2475 rad, the
torque at rest was about −6.0, −3.0 and −6.2 Nm in three separate holds. Each joint moved
less than 0.002 rad in 63–72% of the 0.5 s windows, where `q` and `dq` alone cannot tell
such cases apart.

## Ablation 2: joint or separate arms

| Change in RMSE per episode | Mean (Nm) | Episodes where separate is better |
|---|---:|---:|
| TE on: joint to separate | −0.094 | 10/10 |
| TE on: joint (wide) to separate | −0.090 | 10/10 |
| TE off: joint to separate | −0.062 | 7/10 |
| TE off: joint (wide) to separate | −0.066 | 7/10 |

- Separate arms are better. The result is consistent with TE and weaker without it.
- Joint networks have crosstalk. Replacing the other arm's motion with that of another
  episode raises the joint network's RMSE from 0.886 to 0.958 Nm without TE, and from
  0.224 to 0.227 Nm with it.
- Separate arms also bring the TE model closer to the control law, which lowers its
  external-torque gain from 0.38 to 0.31.

![RMSE by joint](ablation_per_joint.png)

## Manifest split

Episodes 000–007 train; 008–009 select the epoch and are also scored.

| Arms | TE | RMSE (Nm) |
|---|---|---:|
| Joint | off | 0.915 ± 0.011 |
| Separate | off | 0.698 ± 0.015 |
| Joint | on | 0.178 ± 0.005 |
| Separate | on | 0.103 ± 0.003 |

This is the simulated experiment's protocol. The same two episodes select and score the
models, so the numbers are optimistic; the ranking matches cross-validation.

## Method

- **Training:** two-layer LSTM with 128 hidden units, 50 frames of history, AdamW at
  1e-3, dropout 0.1 and batch size 128. Training uses every third window; validation and
  test use all of them. Normalization uses training episodes only, and every
  configuration sees the same batch order.
- **Stopping:** at most 80 epochs, warm-up 10, patience 20, after FACTR 2, Table 3. The
  simulation's fixed 40 epochs were too few with TE. This was decided on fold 0's
  validation curve (episodes 006–007), which are test episodes in fold 4.
- **Folds:** six training episodes, two that select the epoch and two used only for
  testing. Episodes 008–009, marked validation in the manifest, therefore train some folds.
- **Separate arms:** no shared weights, inputs or gradient clipping. One epoch is selected
  for both arms, from the 14-joint validation error.
- **Counterfactual contact:** a smooth deflection is added to one joint of the held-out
  data so that motor torque changes by 2 Nm (0.2 Nm on J5–J7). Deflection and torque are
  related by the PD law fitted on that fold's training episodes. That fit is worse on
  J5–J7 (R² 0.87–0.95), so no conclusion is drawn there.
- **Uncertainty:** the seed deviation covers training randomness only. Training sets
  overlap between folds, so episode counts are not independent tests.

## Files and reproduction

[`cv_summary.csv`](cv_summary.csv) and [`official_summary.csv`](official_summary.csv) hold
every metric, [`summary.json`](summary.json) adds per-joint and per-episode values, and
[`plan_cv.json`](plan_cv.json) and [`plan_official.json`](plan_official.json) record the
settings and the SHA-256 of the script and of each episode. "Official" is the manifest
split. The recordings and checkpoints are not in the repository.

```bash
.venv/bin/python scripts/next_hardware_ablation.py --data <next_varied_v4_hardware_replay> --output <new folder> --protocol cv
.venv/bin/python scripts/next_hardware_ablation.py --data <next_varied_v4_hardware_replay> --output <new folder> --protocol official
```
