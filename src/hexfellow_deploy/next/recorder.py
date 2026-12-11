from pathlib import Path

import numpy as np


class Recorder:
    def __init__(self, joint_names):
        self.joint_names = list(joint_names)
        self.samples = []

    def record(self, time_s, q, qdot, q_cmd, tau_motor, **extra):
        """
        I'm storing one synchronized snapshot.
        q: the current position
        qdot: is the instantaneous velocity
        q_cmd: the goal/target position that's CURRENTLY applied to the motor, when teleop it's continuous
        tau_motor: the current induced motor torque or during sim test is the simulated actuator torques

        """
        time_s = float(time_s)

        if not np.isfinite(time_s):
            raise ValueError("Timestamp must be finite")

        if self.samples and time_s <= self.samples[-1]["time_s"]:
            raise ValueError("Timestamps must increase")

        sample = {"time_s": time_s}

        # looping through the pairs of these
        for name, values in {"q": q, "qdot": qdot, "q_cmd": q_cmd, "tau_motor": tau_motor}.items():
            array = np.array(values, dtype=float, copy=True)
            
            # I'm checking each recorded data must only have 14 joints values (left and right each 7)
            if array.shape != (len(self.joint_names),):
                raise ValueError(f"{name}: expected one value per joint")

            if not np.isfinite(array).all():
                raise ValueError(f"{name}: contains invalid numbers")

            sample[name] = array

        for name, values in extra.items():
            array = np.array(values, copy=True)
            if array.shape not in ((), (len(self.joint_names),)) or not np.isfinite(array).all():
                raise ValueError(f"Invalid additional NEXT field: {name}")
            sample[name] = array
        if self.samples and sample.keys() != self.samples[0].keys():
            raise ValueError("Recording fields cannot change within an episode")

        # Now we have list of dictionary samples
        self.samples.append(sample)

    def save(self, path):
        """Save the episode after collection finishes."""
        if not self.samples:
            raise ValueError("Nothing has been recorded")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # An dictionary that stores the every time step data for each item(q, qdot...)
        # A (N, 14) matrix for everything except times_s
        episode_data = {
            name: np.array([sample[name] for sample in self.samples]) for name in self.samples[0]
        }

        # "xb" prevents accidentally overwriting an existing recording.
        with path.open("xb") as file:
            np.savez_compressed(
                file,
                joint_names=np.array(self.joint_names),
                **episode_data,
            )