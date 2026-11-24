"""Portable IPC exercises use real segments and a fresh spawn interpreter."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
import uuid

import numpy as np
import posix_ipc
import pytest

from hexfellow_deploy.runtime.components.comms import shm_comm
from hexfellow_deploy.runtime.components.comms.shm_comm import DASHMNumPyComm


def topic():
    return DASHMNumPyComm('portable_'+uuid.uuid4().hex, (4,), np.float64)


def test_darwin_names_are_short_stable_and_preserve_logical_names(monkeypatch):
    monkeypatch.setattr(shm_comm, 'sys', SimpleNamespace(platform='darwin'))
    name = 'hexfellow_deploy_' + 'long_camera_topic_' * 8
    first = DASHMNumPyComm(name, (4,), np.float64)
    second = DASHMNumPyComm(name, (4,), np.float64, create=False)
    other = DASHMNumPyComm(name+'other', (4,), np.float64)
    assert first.name == name
    assert first._shm_name == second._shm_name
    assert first._sem_name == second._sem_name
    assert first._shm_name != other._shm_name
    assert len(('/'+first._shm_name).encode()) <= 31
    assert len(first._sem_name.encode()) <= 31
    first.initialize()
    second.initialize()
    try:
        assert first.send((1., np.arange(4, dtype=np.float64)), timeout=.01)
        stamp, values = second.receive(timeout=.01)
        assert stamp == 1.
        np.testing.assert_array_equal(values, np.arange(4, dtype=np.float64))
    finally:
        second.clean_up()
        first.clean_up()


def test_darwin_page_rounded_mapping_uses_declared_size_header(monkeypatch):
    monkeypatch.setattr(shm_comm, 'sys', SimpleNamespace(platform='darwin'))
    original = shm_comm.shared_memory.SharedMemory

    def rounded_mapping(*args, **kwargs):
        if kwargs.get('create'):
            kwargs['size'] = ((kwargs['size']+16383)//16384)*16384
        return original(*args, **kwargs)

    monkeypatch.setattr(shm_comm.shared_memory, 'SharedMemory', rounded_mapping)
    owner = topic()
    owner.initialize()
    try:
        assert owner._shm.size == 16384
        attached = DASHMNumPyComm.attach(owner.name, (4,), np.float64)
        try:
            assert owner.send((3., np.arange(4, dtype=np.float64)), timeout=.01)
            stamp, values = attached.receive(timeout=.01)
            assert stamp == 3.
            np.testing.assert_array_equal(values, np.arange(4, dtype=np.float64))
            assert owner._HEADER.unpack(bytes(owner._shm.buf[:16])) == (owner._HEADER_MAGIC, 40)
        finally:
            attached.clean_up()
        # Both schemas occupy the same physical page; only the header identifies
        # the wrong declaration and prevents silently truncating/expanding data.
        for shape in [(3,), (5,)]:
            wrong = DASHMNumPyComm(owner.name, shape, np.float64, create=False)
            with pytest.raises(ValueError, match='size mismatch'):
                wrong.initialize()
            assert wrong._shm is None and wrong._sem is None
        owner._shm.buf[:8] = b'INVALID!'
        with pytest.raises(ValueError, match='invalid IPC header'):
            DASHMNumPyComm.attach(owner.name, (4,), np.float64)
    finally:
        owner.clean_up()


def test_linux_retains_existing_ipc_names(monkeypatch):
    monkeypatch.setattr(shm_comm, 'sys', SimpleNamespace(platform='linux'))
    comm = topic()
    assert comm._shm_name == comm.name
    assert comm._sem_name == '/da_'+comm.name+'_lock'


def test_darwin_positive_timeout_is_bounded_and_does_not_release_other_owner(monkeypatch):
    comm = topic()
    comm.initialize()
    monkeypatch.setattr(shm_comm, 'sys', SimpleNamespace(platform='darwin'))
    comm._sem.acquire(0)
    try:
        start = time.monotonic()
        with comm._hold(.02) as acquired:
            assert not acquired
        elapsed = time.monotonic()-start
        assert .015 <= elapsed < .5
        with pytest.raises(posix_ipc.BusyError):
            comm._sem.acquire(0)
    finally:
        comm._sem.release()
        comm.clean_up()


def test_darwin_wait_can_acquire_after_another_owner_releases(monkeypatch):
    comm = topic()
    comm.initialize()
    monkeypatch.setattr(shm_comm, 'sys', SimpleNamespace(platform='darwin'))
    comm._sem.acquire(0)
    releasing = threading.Thread(target=lambda: (time.sleep(.02), comm._sem.release()))
    releasing.start()
    try:
        with comm._hold(.5) as acquired:
            assert acquired
        # _hold released its own acquisition.
        comm._sem.acquire(0)
        comm._sem.release()
    finally:
        releasing.join()
        comm.clean_up()


@pytest.mark.parametrize('timeout', [-1., float('nan'), float('inf')])
def test_invalid_timeout_rejected(timeout):
    comm = topic()
    comm.initialize()
    try:
        with pytest.raises(ValueError, match='finite and nonnegative'):
            with comm._hold(timeout):
                pass
    finally:
        comm.clean_up()


def test_failed_attach_does_not_leak_handles_or_unlink_owner():
    owner = topic()
    owner.initialize()
    wrong = DASHMNumPyComm(owner.name, (3,), np.float64, create=False)
    try:
        with pytest.raises(ValueError, match='size mismatch'):
            wrong.initialize()
        assert wrong._shm is None and wrong._sem is None
        attached = DASHMNumPyComm.attach(owner.name, (4,), np.float64)
        attached.clean_up()
        assert owner.send((1., np.zeros(4)), timeout=0)
    finally:
        owner.clean_up()
    assert owner.cleaned_up
    # Repeated cleanup is safe after partial construction/shutdown.
    owner.clean_up()


def test_spawn_reopens_shared_payload_and_child_cleanup_preserves_owner(tmp_path):
    script = tmp_path/'spawn_ipc.py'
    script.write_text(textwrap.dedent('''
        import multiprocessing as mp
        import numpy as np
        import posix_ipc
        import uuid
        from multiprocessing import shared_memory
        from hexfellow_deploy.runtime.components.comms.shm_comm import DASHMNumPyComm

        def worker(comm):
            assert not comm._create
            assert comm.initialized
            timestamp, values = comm.receive(timeout=.1)
            assert timestamp == 1.
            np.testing.assert_array_equal(values, np.arange(4, dtype=np.float64))
            assert comm.send((2., values+10), timeout=.1)
            comm.clean_up()

        if __name__ == '__main__':
            mp.set_start_method('spawn')
            owner = DASHMNumPyComm('spawn_'+uuid.uuid4().hex, (4,), np.float64)
            owner.initialize()
            assert owner.initialized
            owner.send((1., np.arange(4, dtype=np.float64)))
            process = mp.Process(target=worker, args=(owner,))
            try:
                process.start()
                process.join(15)
                assert not process.is_alive()
                assert process.exitcode == 0
                timestamp, values = owner.receive(timeout=.1)
                assert timestamp == 2.
                np.testing.assert_array_equal(values, np.arange(4, dtype=np.float64)+10)
                attached = DASHMNumPyComm.attach(owner.name, (4,), np.float64)
                attached.clean_up()
                assert owner.receive(timeout=.1)[0] == 2.
            finally:
                if process.is_alive():
                    process.terminate()
                    process.join()
                owner.clean_up()
            try:
                shared_memory.SharedMemory(name=owner._shm_name)
                raise AssertionError('owner failed to unlink shared memory')
            except FileNotFoundError:
                pass
            try:
                posix_ipc.Semaphore(owner._sem_name)
                raise AssertionError('owner failed to unlink semaphore')
            except posix_ipc.ExistentialError:
                pass
    '''))
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    assert 'resource_tracker' not in result.stderr
