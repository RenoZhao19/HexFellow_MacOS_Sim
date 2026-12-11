"""Simulation-only forward drive and parked-pose check for the mobile pickup."""

from math import ceil, cos, hypot, isfinite, sin
from time import monotonic


def drive_to_table(plant, executor, *, distance_m=0.85, duration_s=8.0, park_s=1.25,
                   start_sequence=0, on_sample=None):
    """Drive along the initial heading, hold both arms and return the next sequence.

    Call after acquiring an offline SimulationPlant and before enabling ManualTCPControl.
    on_sample(state, remaining_m) records the pre-command state at each simulation tick.
    Actual planar coordinates are available solely to the simulation replay and evaluator.
    """
    if plant.realtime:
        raise ValueError("The mobile pickup rehearsal requires an offline SimulationPlant")
    if not all(isfinite(x) and x > 0 for x in (distance_m, duration_s, park_s)):
        raise ValueError("Drive distance, duration and park time must be finite and positive")
    dt = executor.dt
    drive_ticks = ceil(duration_s / dt)
    park_ticks = ceil(park_s / dt)
    duration_s = drive_ticks * dt
    # Derivative of 10u^3 - 15u^4 + 6u^5 peaks at 1.875.
    if 1.875 * distance_m / duration_s > executor.base_motion.max_speed_m_s:
        raise ValueError("Drive profile exceeds the configured base speed")

    joints = [plant.model.joint(name) for name in plant.base_joints]
    qidx = [int(joint.qposadr[0]) for joint in joints]
    vidx = [int(joint.dofadr[0]) for joint in joints]
    initial_x, initial_y, initial_yaw = plant.data.qpos[qidx]
    forward = (cos(initial_yaw), sin(initial_yaw))
    goal_x = initial_x + distance_m * forward[0]
    goal_y = initial_y + distance_m * forward[1]
    for joint, target in zip(joints[:2], (goal_x, goal_y)):
        if joint.limited[0] and not joint.range[0] <= target <= joint.range[1]:
            raise ValueError("Requested dock is outside the simulation's base joint range")

    sequence = start_sequence
    for i in range(drive_ticks + park_ticks):
        measured = plant.read()
        driving = i < drive_ticks
        if on_sample is not None:
            x, y, _ = plant.data.qpos[qidx]
            on_sample("navigate" if driving else "park", hypot(goal_x - x, goal_y - y))
        if driving:
            # Each velocity sample is the interval-midpoint derivative. Native
            # acceleration limits, arm braking and the short input lease still apply.
            u = (i + 0.5) / drive_ticks
            vx = distance_m / duration_s * 30 * u**2 * (1 - u)**2
            executor.manual_base((vx, 0., 0.), monotonic() + 0.2, measured)
        elif i == drive_ticks:
            executor.hold(measured)
        command, _ = executor.tick(measured)
        plant.submit(sequence, command, executor.ik.last_result.mit)
        plant.advance(dt)
        if plant.acknowledgement(sequence) is None:
            raise RuntimeError("Drive MIT/base command was not applied by the simulated plant")
        sequence += 1

    # The upstream encoder packet deliberately excludes root truth. Use plant
    # state here as an offline acceptance test before starting the parked pickup.
    x, y, yaw = plant.data.qpos[qidx]
    vx, vy, wz = plant.data.qvel[vidx]
    position_error = hypot(goal_x - x, goal_y - y)
    if (position_error > 0.02 or abs(yaw - initial_yaw) > 0.01
            or hypot(vx, vy) > 0.002 or abs(wz) > 0.002):
        raise RuntimeError(
            f"Simulated docking failed: error {position_error:.3f} m, "
            f"yaw change {yaw-initial_yaw:.3f} rad, speed {hypot(vx, vy):.4f} m/s, "
            f"turn rate {wz:.4f} rad/s"
        )
    print(f"Base parked after {hypot(x-initial_x, y-initial_y):.3f} m, "
          f"{1000 * position_error:.1f} mm from the dock, speed {hypot(vx, vy):.4f} m/s",
          flush=True)
    return sequence
