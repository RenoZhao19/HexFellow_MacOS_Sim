# EECS 206A robot: control panel inputs

The machine-local files the [control panel](../../docs/CONTROL_PANEL.md) used on the
EECS 206A robot on 2026-12-09, for setting up another computer for **this robot and
this leader only**. The setup script copies these inputs to local folders; the
panel does not load them directly from this deployment folder.

| File | What it is |
| --- | --- |
| `configs/local/panel.json` | Panel settings: controller names (`arm_host`, `lift_host`), last endpoints, mapping and checkpoint. The network interface is left out: it differs per computer, and the Connection page saves it. |
| `configs/local/position_mapping_review.json` | Reviewed POSITION mapping of this robot |
| `configs/local/leader_arm/` | Leader calibration (`*_mapping_draft.json` and the references they name) |
| `runs/next_hw_20261208_qv/best.pt` | NEXT checkpoint for Compliance and optional leader force feedback, with its training summary |

No trajectory folder is included: the panel starts without one, with Connection,
Teleop (Return to zero included) and Compliance.

Use the [repository setup steps](../../README.md#set-up-once) with
`--deployment eecs206a`. Setup installs the dependencies and copies these files
without overwriting existing local settings, calibration or checkpoints. The
Connection page selects the Ethernet interface for the new laptop. Compare
existing local files with this folder before deciding to replace them.

Re-check the zero, the mapping and the leader calibration on the robot before
moving it; a copied file is not a commissioning.
