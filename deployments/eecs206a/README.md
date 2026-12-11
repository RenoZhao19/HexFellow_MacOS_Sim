# EECS 206A robot: control panel inputs

The machine-local files the [control panel](../../docs/CONTROL_PANEL.md) used on the
EECS 206A robot on 2026-12-09, for setting up another computer for **this robot and
this leader only**. Nothing reads this folder: the repository defaults stay
uncommissioned until these files are copied into place.

| File | What it is |
| --- | --- |
| `configs/local/panel.json` | Panel settings: controller names (`arm_host`, `lift_host`), last endpoints, mapping and checkpoint. The network interface is left out: it differs per computer, and the Connection page saves it. |
| `configs/local/position_mapping_review.json` | Reviewed POSITION mapping of this robot |
| `configs/local/leader_arm/` | Leader calibration (`*_mapping_draft.json` and the references they name) |
| `checkpoints/qv_script_1208/best.pt` | NEXT model (inputs q, qdot; scripted recordings of 2026-12-08) for Compliance and force feedback, with its training summary. The panel lists the models in `checkpoints/`. |

No trajectory folder is included: the panel starts without one, with Connection,
Teleop (Return to zero included) and Compliance.

Copy without overwriting anything already there, from the repository root:

```bash
cp -Rn deployments/eecs206a/configs deployments/eecs206a/checkpoints .
```

On macOS, an exit status of 1 with no message means a file already existed and was
kept. Compare it with this folder if it should be replaced.

Re-check the zero, the mapping and the leader calibration on the robot before
moving it; a copied file is not a commissioning.
