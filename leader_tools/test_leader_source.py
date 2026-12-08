import json
import multiprocessing as mp
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from arms import DEFAULT_IDS
from leader_source import FAILED, LeaderSource, serve, side_ports

REFERENCE_DEG = {'left': [90, 90, 90, 0, 0, 0, 0], 'right': [-90, 90, -90, 0, 0, 0, 0]}
SIGNS = {'left': [1, 1, -1, 1, -1, -1, 1], 'right': [1, -1, -1, -1, -1, 1, 1]}


def write_mappings(folder, *, captured=True):
    paths = {}
    for side in ('left', 'right'):
        (folder/f'{side}_reference.json').write_text(json.dumps(dict(
            side=side, ids=list(DEFAULT_IDS[side]), reference_counts=[2048]*7)))
        paths[side] = folder/f'{side}_mapping.json'
        paths[side].write_text(json.dumps(dict(
            side=side, reference_file=f'{side}_reference.json', reference_joint_deg=REFERENCE_DEG[side],
            signs=SIGNS[side], counts_per_turn=4096, ids=list(DEFAULT_IDS[side]),
            reference_status='captured' if captured else 'needs_capture')))
    return paths


class FakeReader:
    """Every servo sits 1024 counts (90 degrees) past its reference."""
    closed = 0

    def __init__(self, port, motors, fail_after=None):
        self.motors, self.fail_after, self.count = motors, fail_after, 0

    def sample(self):
        self.count += 1
        if self.fail_after is not None and self.count > self.fail_after:
            raise RuntimeError('[TxRxResult] There is no status packet!')
        time.sleep(.002)
        return dict(monotonic_s=time.monotonic(), motors=[dict(id=i, position=3072) for i in self.motors])

    def close(self):
        type(self).closed += 1


def open_fake(port, motors):
    return FakeReader(port, motors)


def open_failing(port, motors):
    return FakeReader(port, motors, fail_after=5)


def open_failing_later(port, motors):
    # Long enough (about 0.4 s) for start() to see a good sample first.
    return FakeReader(port, motors, fail_after=200)


class ServeTests(unittest.TestCase):
    def run_serve(self, arms, mappings, ports, open_reader, seconds=.1):
        shared = mp.Array('d', [0., 0., 0.]+[float('nan')]*14)
        stop = threading.Event()
        # Keep the sending end open: a closed pipe also polls as readable.
        receiver, self.sender = mp.Pipe(duplex=False)
        thread = threading.Thread(target=serve, args=(shared, stop, self.sender, arms, mappings, ports, open_reader))
        thread.start()
        time.sleep(seconds)
        stop.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        return shared[:], receiver

    def test_both_arms_on_one_port_publish_mapped_radians(self):
        opened = []
        def open_reader(port, motors):
            opened.append((port, motors))
            return FakeReader(port, motors)
        FakeReader.closed = 0
        with tempfile.TemporaryDirectory() as folder:
            row, errors = self.run_serve(('left', 'right'), write_mappings(Path(folder)),
                                         side_ports('/dev/shared'), open_reader)
        self.assertEqual(opened, [('/dev/shared', list(DEFAULT_IDS['left'])+list(DEFAULT_IDS['right']))])
        self.assertGreater(row[0], 5)
        self.assertLess(time.monotonic()-row[1], 1.)
        expected = [q+90*s for side in ('left', 'right') for q, s in zip(REFERENCE_DEG[side], SIGNS[side])]
        np.testing.assert_allclose(np.degrees(row[3:]), expected)
        self.assertFalse(errors.poll())
        self.assertEqual(FakeReader.closed, 1)

    def test_single_arm_leaves_the_other_unread(self):
        with tempfile.TemporaryDirectory() as folder:
            row, _ = self.run_serve(('right',), write_mappings(Path(folder)),
                                    side_ports('/dev/a', '/dev/b'), open_fake)
        self.assertTrue(np.isnan(row[3:10]).all())
        np.testing.assert_allclose(np.degrees(row[10:]), [q+90*s for q, s in zip(REFERENCE_DEG['right'], SIGNS['right'])])

    def test_read_failure_is_reported_and_the_port_closed(self):
        FakeReader.closed = 0
        with tempfile.TemporaryDirectory() as folder:
            row, errors = self.run_serve(('left',), write_mappings(Path(folder)), side_ports('/dev/a'), open_failing)
        self.assertEqual(row[2], FAILED)
        self.assertIn('no status packet', errors.recv())
        self.assertEqual(FakeReader.closed, 1)

    def test_uncaptured_reference_never_opens_the_port(self):
        def unsafe(port, motors):
            self.fail('Serial port opened without a captured reference')
        with tempfile.TemporaryDirectory() as folder:
            row, errors = self.run_serve(('left',), write_mappings(Path(folder), captured=False),
                                         side_ports('/dev/a'), unsafe)
        self.assertEqual(row[2], FAILED)
        self.assertIn('Capture your left leader reference first', errors.recv())


class ProcessTests(unittest.TestCase):
    def test_spawned_reader_delivers_fresh_samples_and_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            source = LeaderSource('both', write_mappings(Path(folder)), side_ports('/dev/shared'), open_fake)
            try:
                first = source.start()
                self.assertIs(first, source)
                time.sleep(.05)
                sample = source.latest()
                self.assertIsNone(sample.fault)
                self.assertLess(time.monotonic()-sample.time_s, .05)
                self.assertEqual(sample.positions.shape, (14,))
                self.assertTrue(np.isfinite(sample.positions).all())
            finally:
                source.close()
            self.assertFalse(source.process.is_alive())
            self.assertIsNone(source.latest().fault)

    def test_spawned_reader_failure_becomes_a_source_fault(self):
        with tempfile.TemporaryDirectory() as folder:
            source = LeaderSource('left', write_mappings(Path(folder)), side_ports('/dev/a'), open_failing_later)
            try:
                source.start()
                deadline = time.monotonic()+5
                while source.latest().fault is None and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertIn('no status packet', source.latest().fault)
            finally:
                source.close()

    def test_start_failure_raises_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as folder:
            source = LeaderSource('left', write_mappings(Path(folder), captured=False), side_ports('/dev/a'), open_fake)
            with self.assertRaisesRegex(RuntimeError, 'Capture your left leader reference first'):
                source.start()
            self.assertFalse(source.process.is_alive())


if __name__ == '__main__':
    unittest.main()
