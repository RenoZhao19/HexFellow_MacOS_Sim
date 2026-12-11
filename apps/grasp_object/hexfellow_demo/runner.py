"""Run a single pickup on a panel worker thread with vision on a separate worker."""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from typing import Callable, Protocol

from .controller import PickController, Point, State
from .perception import Observation


class Camera(Protocol):
    def observe(self, label: str, reference: Point | None = None,
                max_distance_m: float = 0.035) -> Observation | None: ...


def run_pick(controller: PickController, camera: Camera, *,
             cancel: Event | None = None,
             on_state: Callable[[State], None] | None = None) -> State:
    """Drive a commissioned arm at 50 Hz. The caller owns the open camera and arm.

    Set cancel from another thread for an operator stop. on_state runs on the
    control thread and should just enqueue a panel update. Arm hold is requested
    before this function waits for outstanding camera work on exit.
    """
    frame: Future | None = None
    previous = None
    with ThreadPoolExecutor(max_workers=1) as vision:
        try:
            while controller.state not in controller.terminal_states:
                started = time.monotonic()
                if cancel is not None and cancel.is_set():
                    controller.stop()
                    break
                if on_state and controller.state != previous:
                    on_state(controller.state)
                previous = controller.state
                observation = None
                if controller.state in (State.ACQUIRE, State.VERIFY):
                    if frame is None:
                        frame = vision.submit(camera.observe, controller.config.label,
                                              controller.target, controller.config.target_tol_m)
                    if frame.done():
                        observation = frame.result()
                        frame = None
                controller.step(time.monotonic(), observation)
                if controller.state not in controller.terminal_states:
                    time.sleep(max(0.0, started + 0.02 - time.monotonic()))
        except KeyboardInterrupt:
            controller.stop()
        except Exception as exc:
            controller.fault(str(exc))
    if on_state:
        on_state(controller.state)
    return controller.state
