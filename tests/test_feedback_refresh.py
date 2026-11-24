"""Feedback lock contention must not feed stale cache into stateful PinkIK."""
from contextlib import ExitStack
import time
import uuid

import pytest
from hexfellow_deploy.workspace import activate
from pathlib import Path
activate(Path(__file__).resolve().parents[1])
from hexfellow_deploy.robotics.control.feedback_policy import FeedbackAgeError, validate_received
from hexfellow_deploy.backend import BackendProxy
from hexfellow_deploy.reference import ReferenceOwner
from hexfellow_deploy.control_topics import FeedbackTopic
from hexfellow_deploy.robot.joints import JOINTS


def row(stamp):
    return dict(measured=dict(timestamp_s=stamp, joint_positions=dict.fromkeys(JOINTS,0.),
                joint_velocities=dict.fromkeys(JOINTS,0.), gripper_state=dict(left='closed',right='open')),
                received=dict.fromkeys(('left', 'right', 'base', 'theta'), stamp))


def proxy_for(topic):
    proxy = object.__new__(BackendProxy)
    proxy.feedback = topic
    proxy.status = type('Status', (), {'get': lambda self: None})()
    proxy.selected = row(time.monotonic()-.055)
    proxy.command_deadline = time.monotonic()+.09
    return proxy


def test_real_shm_busy_read_reproduces_stale_cache_then_refresh_recovers():
    topic = FeedbackTopic('feedback_retry_'+uuid.uuid4().hex)
    topic.initialize()
    proxy = proxy_for(topic)
    published = []
    try:
        # Synchronize the publication with the retry itself, rather than relying
        # on a timer thread to run inside a real command/sensor health deadline.
        with ExitStack() as writer:
            assert writer.enter_context(topic._hold(None))
            old = proxy.read()
            assert proxy.feedback_read['acquired'] is False
            with pytest.raises(FeedbackAgeError):
                validate_received(proxy.received_for(old), time.monotonic())

            def publish_after_retry(retries):
                assert retries == 1
                writer.close()
                fresh = row(time.monotonic())
                published.append(fresh)
                assert topic.put(fresh, timeout=.02)

            owner = ReferenceOwner()
            solves = []
            measured = proxy.read_for_control(timeout_s=.1, min_validity_s=.006,
                                              on_wait=publish_after_retry)
        owner.generate(lambda: solves.append(measured))
        assert proxy.feedback_refresh['retries'] == 1
        assert solves == [published[0]['measured']]
        assert measured['timestamp_s'] == published[0]['measured']['timestamp_s']
        assert proxy.received_for(measured) == published[0]['received']
        validate_received(proxy.received_for(measured), time.monotonic())
    finally:
        topic.clean_up()


def test_stalled_publication_does_not_reset_prior_command_deadline():
    class StaleTopic:
        def get(self, **kwargs):
            return row(time.monotonic()-.055)
    proxy = proxy_for(StaleTopic())
    deadline = proxy.command_deadline = time.monotonic()+.02
    owner = ReferenceOwner()
    with pytest.raises(RuntimeError, match='health deadline; IK not advanced'):
        measured = proxy.read_for_control(timeout_s=.1, min_validity_s=.006)
        owner.generate(lambda: measured)
    assert proxy.command_deadline == deadline
    assert owner.generated == 0


@pytest.mark.parametrize('condition', ['stop', 'backend_fault', 'future_clock'])
def test_refresh_does_not_hide_stop_device_failure_or_bad_clocks(condition):
    class Topic:
        def get(self, **kwargs):
            return row(time.monotonic()+1 if condition == 'future_clock' else time.monotonic())
    proxy = proxy_for(Topic())
    if condition == 'backend_fault':
        proxy.status.get = lambda: {'fault': 'device disconnected'}
    with pytest.raises((ValueError, RuntimeError)):
        proxy.read_for_control(timeout_s=.1, min_validity_s=.006, stopped=lambda: condition == 'stop')
