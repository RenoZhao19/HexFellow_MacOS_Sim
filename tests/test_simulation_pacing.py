"""Physics retains fixed steps and wall speed despite coarse OS wakeups."""
from types import SimpleNamespace

from hexfellow_deploy import simulation


class CoarseWakeup:
    def __init__(self, clock, *, wakeup_s=.01, stop_s=.5):
        self.clock = clock
        self.wakeup_s = wakeup_s
        self.stop_s = stop_s
        self.waits = []

    def is_set(self):
        return self.clock[0] >= self.stop_s

    def wait(self, timeout):
        self.waits.append(timeout)
        self.clock[0] += max(timeout, self.wakeup_s)
        return self.is_set()


def make_plant(monkeypatch, *, wakeup_s=.01):
    clock = [0.]
    monkeypatch.setattr(simulation.time, 'monotonic', lambda: clock[0])
    plant = object.__new__(simulation.SimulationPlant)
    plant.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
    plant.stop_event = CoarseWakeup(clock, wakeup_s=wakeup_s)
    plant.error = None
    steps = []

    def cycle():
        steps.append(plant.model.opt.timestep)
        clock[0] += .0002  # Include work time, not only the scheduled sleep.

    plant._cycle = cycle
    return plant, clock, steps


def test_coarse_wakeups_do_not_accumulate_physics_clock_drift(monkeypatch):
    plant, clock, steps = make_plant(monkeypatch)
    plant._run()
    assert plant.error is None
    # The old relative-wait loop advances only ~0.1 physics seconds here.
    assert abs(sum(steps) - clock[0]) < .012
    assert set(steps) == {.002}
    assert plant.stop_event.waits and min(plant.stop_event.waits) > 0


def test_long_scheduler_stall_faults_without_replaying_backlog(monkeypatch):
    plant, _, steps = make_plant(monkeypatch, wakeup_s=.2)
    plant._run()
    assert 'behind wall time' in plant.error
    assert steps == [.002]


def test_stop_is_checked_between_catchup_steps(monkeypatch):
    plant, _, steps = make_plant(monkeypatch)
    stopped = [False]
    plant.stop_event.is_set = lambda: stopped[0]
    original_cycle = plant._cycle

    def cycle():
        original_cycle()
        if len(steps) == 3:
            stopped[0] = True

    plant._cycle = cycle
    plant._run()
    assert plant.error is None
    assert len(steps) == 3
