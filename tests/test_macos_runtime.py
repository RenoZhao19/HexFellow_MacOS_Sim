"""Exercise the macOS process model on every CI host, without robot devices."""
import multiprocessing as mp
import os
import signal
import threading
import time
import uuid

import pytest

from hexfellow_deploy.manager import InterfaceManager
from hexfellow_deploy.dashboard import DashboardComponent
from hexfellow_deploy.runtime.components.interface.base_interface import DABaseInterface
from hexfellow_deploy.runtime.utils.comm_utils import set_affinity, set_rt
from hexfellow_deploy.scheduling import runtime_state
from hexfellow_deploy.topics import JsonTopic


class SpawnPublisher(DABaseInterface):
    def __init__(self, name, topic):
        super().__init__(name, [topic], time_budget=.01)
        self.topic = topic

    def initialize(self):
        self._initialized.value = True
        return True

    def clean_up(self):
        self._cleaned_up.value = True
        return True

    def run(self):
        self._ready.value = True
        while not self.stopping:
            self.topic.put(dict(pid=os.getpid(), value=42), timeout=.01)
            time.sleep(.01)


class ForegroundReader(SpawnPublisher):
    def run(self):
        assert threading.current_thread() is threading.main_thread()
        self._ready.value = True
        deadline = time.monotonic()+10.
        while not self.stopping and time.monotonic() < deadline:
            row = self.topic.get(timeout=.01)
            if row:
                assert row['pid'] != os.getpid()
                assert row['value'] == 42
                self.signal_stop()
                return
            time.sleep(.01)
        raise TimeoutError('Spawned publisher did not publish to foreground reader')


class InterruptingPublisher(SpawnPublisher):
    def run(self):
        super().run()
        # Model a supervisor and an operator both requesting stop while the
        # parent is joining workers after its foreground viewer has returned.
        for _ in range(2):
            os.kill(os.getppid(), signal.SIGINT)
            time.sleep(.05)


def _spawn_manager_probe(sender, output, interrupt_shutdown):
    """Create all synchronization primitives inside the spawn context."""
    os.environ['HEXFELLOW_OUTPUT'] = output
    topic = JsonTopic('spawn_manager_'+uuid.uuid4().hex)
    health = JsonTopic('spawn_health_'+uuid.uuid4().hex)
    publisher_class = InterruptingPublisher if interrupt_shutdown else SpawnPublisher
    publisher = publisher_class('publisher', topic)
    viewer = ForegroundReader('viewer', topic)
    dashboard = DashboardComponent('dashboard', topic, topic, topic, port=0, health=health)
    manager = InterfaceManager(topics={'state': topic, 'health': health},
        interface={'publisher': publisher, 'viewer': viewer, 'dashboard': dashboard}, preprocess={},
        input={}, inference={}, output={}, loop_time=.02, shutdown_timeout_s=2.,
        foreground_component='viewer')
    assert all(process.name != 'viewer' for process in manager._processes)
    previous_handler = signal.getsignal(signal.SIGINT)
    manager.run_all()
    from multiprocessing import shared_memory
    for comm in (topic, health):
        try:
            leaked = shared_memory.SharedMemory(name=comm._shm_name)
        except FileNotFoundError:
            pass
        else:
            leaked.close()
            raise AssertionError('Manager did not unlink shared memory during teardown')
    sender.send(dict(health=manager._health_state, pid=os.getpid(),
                     start_method=mp.get_start_method(),
                     exitcodes=[process.exitcode for process in manager._processes],
                     monitor_alive=manager._health_thread.is_alive(),
                     sigint_restored=signal.getsignal(signal.SIGINT) == previous_handler))
    sender.close()


@pytest.mark.parametrize('interrupt_shutdown', [False, True])
def test_spawned_workers_share_topics_with_foreground_component_and_stop(tmp_path, interrupt_shutdown):
    context = mp.get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_spawn_manager_probe,
                              args=(sender, str(tmp_path), interrupt_shutdown))
    process.start()
    sender.close()
    try:
        assert receiver.poll(25), 'Spawned manager did not finish'
        result = receiver.recv()
        process.join(5)
        assert process.exitcode == 0
        assert result['start_method'] == 'spawn'
        assert result['exitcodes'] == [0, 0, 0]
        assert result['monitor_alive'] is False
        assert result['sigint_restored'] is True
        assert result['health']['fault'] is None
        viewer = result['health']['components']['viewer']
        assert viewer['execution'] == 'foreground'
        assert viewer['pid'] == result['pid']
        assert viewer['phase'] == 'stopped'
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        receiver.close()


def test_scheduling_without_linux_apis(monkeypatch):
    for name in ('sched_getaffinity', 'sched_setaffinity', 'sched_setscheduler',
                 'sched_getscheduler', 'sched_getparam', 'SCHED_FIFO', 'SCHED_RR'):
        monkeypatch.delattr(os, name, raising=False)
    assert set_rt() is False
    assert set_affinity([0]) is False
    state = runtime_state()
    assert state['affinity'] == []
    assert state['scheduler'] is None
    assert state['priority'] is None
    assert state['realtime_guarantee'] is False


def test_shutdown_restores_sigint_handler_and_propagates_cleanup_failure(monkeypatch):
    manager = object.__new__(InterfaceManager)
    previous_handler = signal.getsignal(signal.SIGINT)

    def failed_cleanup():
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        raise OSError('failed to unlink IPC')

    monkeypatch.setattr(manager, '_shutdown_components', failed_cleanup)
    with pytest.raises(OSError, match='failed to unlink IPC'):
        manager._shutdown()
    assert signal.getsignal(signal.SIGINT) == previous_handler
