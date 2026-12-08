"""Newest leader joint angles, read by a separate read-only process.

One SYNC_READ of both arms busy-polls the serial port for about 12 ms inside
the Dynamixel SDK. A 100 Hz control loop cannot spend that, so the port lives
in its own process and the control loop only copies the newest sample.
Only PING/READ/SYNC_READ are sent; nothing is written to the servos.
"""
import multiprocessing as mp
from pathlib import Path
import signal
import time

import numpy as np

from arms import SIDES, parse_arms, reader_groups

# Shared layout: sample number, time.monotonic() of the reading, state, then
# left J1..J7 and right J1..J7 in radians (NaN for an arm that is not read).
STARTING, RUNNING, FAILED = 0., 1., 2.
PARTS = {'left': slice(3, 10), 'right': slice(10, 17)}
START_TIMEOUT_S = 10.


def serve(shared, stop, errors, arms, mappings, ports, open_reader=None):
    """Read the selected arms until ``stop`` is set; report the first failure."""
    readers = {}
    try:
        from paths import require_captured_reference
        from preview_leader import ContinuousEncoderMapping, load_mapping, positions
        configs, encoders = {}, {}
        for side in arms:
            config, baseline = load_mapping(Path(mappings[side]), side)
            require_captured_reference(config)
            configs[side], encoders[side] = config, ContinuousEncoderMapping(config, baseline)
        ids = {side: tuple(configs[side]['ids']) for side in arms}
        groups = reader_groups(arms, ports, ids)
        if open_reader is None:
            from read_leader import Reader
            open_reader = lambda port, motors: Reader(port, 1_000_000, positions_only=True, ids=motors)
        for port, sides in groups.items():
            readers[port] = open_reader(port, [i for side in sides for i in ids[side]])
        row = [0., 0., RUNNING]+[float('nan')]*14
        while not stop.is_set():
            fresh = {port: reader.sample() for port, reader in readers.items()}
            for port, sides in groups.items():
                for side in sides:
                    row[PARTS[side]] = np.radians(encoders[side].update(positions(fresh[port], ids[side]))).tolist()
            row[0] += 1
            row[1] = min(sample['monotonic_s'] for sample in fresh.values())
            with shared.get_lock():
                shared[:] = row
    except BaseException as error:
        # The text is queued before the flag, so a reader of the flag finds it.
        errors.send(f'{type(error).__name__}: {error}')
        with shared.get_lock():
            shared[2] = FAILED
    finally:
        for reader in readers.values():
            reader.close()


def _process(*args):
    # Ctrl-C reaches the whole terminal process group. The control process
    # decides when to stop; the reader must outlive the stop sequence.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    serve(*args)


class LeaderSource:
    """``latest()`` for the streaming POSITION session; owns the reader process."""

    def __init__(self, arms, mappings, ports, open_reader=None):
        from hexfellow_deploy.robotics.hardware.position_stream import TargetSample
        self.sample_type = TargetSample
        self.arms = parse_arms(arms)
        context = mp.get_context('spawn')
        self.shared = context.Array('d', [0., 0., STARTING]+[float('nan')]*14)
        self.stop = context.Event()
        self.errors, sender = context.Pipe(duplex=False)
        self.fault = None
        self.process = context.Process(target=_process, name='leader-reader', daemon=True, args=(
            self.shared, self.stop, sender, self.arms, {side: str(mappings[side]) for side in self.arms},
            {side: ports[side] for side in self.arms}, open_reader))

    def start(self, timeout_s=START_TIMEOUT_S):
        self.process.start()
        deadline = time.monotonic()+timeout_s
        while time.monotonic() < deadline:
            sample = self.latest()
            if sample is not None:
                if sample.fault:
                    self.close()
                    raise RuntimeError(sample.fault)
                return self
            time.sleep(.01)
        self.close()
        raise RuntimeError('Leader reader did not deliver a sample')

    def latest(self):
        """Newest sample, None before the first one. Never blocks on the serial port."""
        with self.shared.get_lock():
            row = self.shared[:]
        if self.fault is None:
            if row[2] == FAILED:
                try:
                    self.fault = self.errors.recv() if self.errors.poll() else 'leader reader failed'
                except EOFError:
                    self.fault = 'leader reader failed'
            elif self.process.pid is not None and not self.process.is_alive() and not self.stop.is_set():
                self.fault = 'leader reader exited'
        if self.fault is None and row[0] == 0:
            return None
        return self.sample_type(row[1], np.array(row[3:]), self.fault)

    def close(self):
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(2.)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2.)


def side_ports(port, right_port=None):
    return dict(zip(SIDES, (port, right_port or port)))
