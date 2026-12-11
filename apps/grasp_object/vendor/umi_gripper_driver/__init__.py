"""Host driver for the two UMI servo grippers, 003L and 003R (docs/UMI_GRIPPER_DRIVER_PLAN.md).

Import rule (plan section 4.2): files here import only the standard library, numpy, and each other with relative
imports. They never import `henry_policy` or `hexfellow_deploy`, so the folder can move as is. `record.py` imports
`mcap` inside the one function that writes MCAP. All bridge knowledge is in `henry_policy/deploy/umi_bridge.py`.

Fault rule. This driver RELEASES on every fault: torque off on both servos of both grippers, written 3 times and
read back (R19). That follows the bring-up handoff (`docs/umi_gripper_handoff/docs/GRIPPER_DRIVER_HANDOFF.md`), which
prevails over the plan's decision 3 (freeze) by the owner's rule of 2026-11-28. The plan's freeze machinery is not
built. Everything else follows the plan unless a module docstring says otherwise.

There is no firmware watchdog. If this process or the USB link dies with torque on, the servos hold their last goal
at full strength, and only cutting 12 V to J4 stops them (`driver.BANNER`).

Modules, in dependency order:

- `facts`         the two grippers' stored values, keyed by UID, and the firmware CRC
- `angles`        encoder and servo angles, opening and shear
- `frames`        CRC-8, the board's frame parser, S / T / M / F decoding, and frame encoding for the sim
- `sts`           STS3250 packets, the whitelist, reply parsing, servo state
- `clock`         master ticks to ns, ClockMap
- `force`         spans, zero by hand, automatic zero, spike filter, the local zero store
- `policy_io`     the 100 ms sensor window the policy reads
- `safety`        every rule R1-R21 as pure functions
- `encoder_loop`  the learned (servo - encoder) correction
- `motion`        clamped targets in, servo goal writes out
- `config`        DriverConfig and the mounting file
- `port`          finding a gripper by UID, the exclusive tty, the one reader thread, servo transactions
- `record`        raw byte log, replay, MCAP log
- `sim_board`     a software board with two servos, for runs with no gripper
- `driver`        one gripper: states, the loop thread, faults, torque on and off
- `pair`          both grippers: hands, shear signs, shared faults, the policy observation
"""
