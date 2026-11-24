"""Lifecycle diagnostics use real DA processes and SHM, without any devices."""
import json
import multiprocessing as mp
import os
import threading
import time
import uuid
from urllib.request import urlopen

import numpy as np
import pytest
from hexfellow_deploy.runtime.components.interface.base_interface import DABaseInterface

from hexfellow_deploy.dashboard import DashboardComponent
from hexfellow_deploy.manager import InterfaceManager
from hexfellow_deploy.topics import JsonTopic


class Probe(DABaseInterface):
    def __init__(self, name, behavior):
        super().__init__(name, [], time_budget=.001)
        self.behavior = behavior
        self.ticks = mp.Value('i', 0)

    def initialize(self):
        self._initialized.value = True
        return True

    def clean_up(self):
        self._cleaned_up.value = True
        return True

    def run(self):
        self._ready.value = True
        if self.behavior == 'exception':
            raise ValueError('Camera renderer failed')
        if self.behavior == 'crash':
            os._exit(7)
        if self.behavior == 'return':
            return
        if self.behavior == 'stop':
            self.signal_stop()
            return
        while not self.stopping:
            with self.ticks.get_lock():
                self.ticks.value += 1
            # Deliberately exceeds the declared budget. Lifecycle reporting does
            # not turn an ordinary slow cycle into a component failure.
            time.sleep(.02)


def start_manager(monkeypatch, tmp_path, behavior):
    import hexfellow_deploy.runtime.manager as da_manager
    monkeypatch.setattr(da_manager, 'set_rt', lambda **kwargs: None)
    monkeypatch.setattr(da_manager, 'set_affinity', lambda affinity: None)
    monkeypatch.setenv('HEXFELLOW_OUTPUT', str(tmp_path))
    health = JsonTopic('health_'+uuid.uuid4().hex)
    camera, control = Probe('camera', behavior), Probe('control', 'clock')
    manager = InterfaceManager(topics={'health': health}, interface={'camera': camera, 'control': control},
        preprocess={}, input={}, inference={}, output={}, loop_time=.02, shutdown_timeout_s=.5)
    for process in manager._processes:
        process.start()
    return manager, health, camera, control


@pytest.mark.parametrize('behavior, detail', [
    ('exception', 'ValueError: Camera renderer failed'),
    ('crash', 'UnexpectedExit: process exited with code 7'),
    ('return', 'UnexpectedExit: component returned without a stop request'),
])
def test_component_failure_visible_without_blocking_control(monkeypatch, tmp_path, behavior, detail):
    manager, health, camera, control = start_manager(monkeypatch, tmp_path, behavior)
    try:
        until = time.monotonic()+3.
        while time.monotonic() < until:
            snapshot = manager._poll_health()
            if detail in (snapshot['fault'] or ''):
                break
            time.sleep(.01)
        assert snapshot['fault'] == f'camera: {detail}'
        assert health.get(timeout=.01)['fault'] == snapshot['fault']
        assert json.loads((tmp_path/'component_health.json').read_text())['fault'] == snapshot['fault']
        before = control.ticks.value
        # Verify progress, not that the OS schedules a fresh spawned worker
        # within an arbitrary 100-ms sleep on a shared CI host.
        deadline = time.monotonic()+5.
        while control.ticks.value <= before and time.monotonic() < deadline:
            manager._poll_health()
            time.sleep(.01)
        assert control.ticks.value > before
        assert not control.stopping
        if behavior == 'exception':
            assert 'raise ValueError' in snapshot['components']['camera']['traceback']
    finally:
        manager._shutdown()
    assert all(process.exitcode is not None for process in manager._processes)


@pytest.mark.parametrize('behavior', ['clock', 'stop'])
def test_budget_overrun_and_requested_stop_are_not_process_faults(monkeypatch, tmp_path, behavior):
    manager, health, camera, control = start_manager(monkeypatch, tmp_path, behavior)
    try:
        # Spawn starts a fresh interpreter on macOS; do not count import time
        # against the deliberately short observation interval below.
        deadline = time.monotonic()+10.
        while control.ticks.value < 2 and time.monotonic() < deadline:
            manager._poll_health()
            time.sleep(.01)
        until = time.monotonic()+.15
        while time.monotonic() < until:
            assert manager._poll_health()['fault'] is None
            time.sleep(.01)
        assert control.ticks.value > 1
    finally:
        manager._shutdown()
    assert json.loads((tmp_path/'component_health.json').read_text())['fault'] is None


def test_dashboard_serves_fault_and_registered_depth(monkeypatch):
    import hexfellow_deploy.dashboard as module
    servers = []
    original = module.ThreadingHTTPServer
    def server(*args, **kwargs):
        result = original(*args, **kwargs)
        servers.append(result)
        return result
    monkeypatch.setattr(module, 'ThreadingHTTPServer', server)
    class Topic:
        name = 'test'
        def __init__(self, value):
            self.value = value
        def get(self, **kwargs):
            return self.value
    health = dict(fault='camera: ValueError: camera failed', components={'camera': {'phase': 'failed'}})
    image = dict(rgb=np.zeros((24,32,3),dtype=np.uint8), depth_m=np.ones((24,32),dtype=np.float32))
    wrist = Topic(dict(rgb=image['rgb'], received_s=time.monotonic()))
    dashboard = DashboardComponent('dashboard', Topic({'phase':'running'}), Topic({'phase':'thinking'}),
                                   Topic(image), health=Topic(health), port=0, wrist_images=wrist)
    dashboard.initialize()
    thread = threading.Thread(target=dashboard.run, daemon=True)
    thread.start()
    try:
        until = time.monotonic()+2.
        while not dashboard.ready and time.monotonic() < until:
            time.sleep(.005)
        assert dashboard.ready
        base = f'http://127.0.0.1:{servers[0].server_port}'
        with urlopen(base+'/status', timeout=1.) as response:
            assert json.load(response)['health'] == health
        with urlopen(base+'/', timeout=1.) as response:
            page = response.read()
            assert b'Component health' in page and b's.health?.fault' in page and b'/depth.jpg' in page
            assert b'id="decision-summary"' in page and b'Agent decision summary' in page
        with urlopen(base+'/depth.jpg', timeout=1.) as response:
            assert response.headers['Content-Type'] == 'image/jpeg'
            assert response.read().startswith(b'\xff\xd8')
        wrist.value['received_s'] = time.monotonic()
        with urlopen(base+'/wrist.jpg',timeout=1.) as response:
            assert response.headers['Content-Type']=='image/jpeg'
        from test_wrist_camera import physical_builder, physical_feedback
        stamp = time.monotonic()
        wrist.value = physical_builder().observation(image['rgb'], stamp, physical_feedback(stamp),
                                                     [[100.,0,16.],[0,100.,12.],[0,0,1.]])
        with urlopen(base+'/status', timeout=1.) as response:
            status = json.load(response)['wrist']
            assert status['extrinsics_available'] is True
            assert status['geometry']['calibration_status']=='candidate_requires_physical_validation'
        assert b'candidate calibration' in page
        wrist.value['received_s'] -= 1.
        from urllib.error import HTTPError
        with pytest.raises(HTTPError) as error:
            urlopen(base+'/wrist.jpg',timeout=1.)
        assert error.value.code == 503
    finally:
        dashboard.signal_stop()
        thread.join(2.)
        dashboard.clean_up()
    assert not thread.is_alive()


def test_dashboard_keeps_decision_on_busy_read_and_restores_durable_failure(tmp_path):
    class Topic:
        name = 'test'
        def __init__(self, value=None): self.value = value
        def get(self, **kwargs): return self.value
    action = {'left': {'gripper_open': 1}, 'right': {'gripper_open': 0}}
    decision = Topic(dict(phase='submitted', action=action, published_s=1.))
    control = Topic(dict(phase='running'))
    dashboard = DashboardComponent('dashboard', control, decision, Topic(), output=str(tmp_path))
    assert dashboard.snapshot()['decision']['action'] == action
    decision.value = None
    assert dashboard.snapshot()['decision']['action'] == action
    (tmp_path/'decisions.jsonl').write_text(json.dumps(dict(phase='stopped', action=action,
        error='original control fault', published_s=2.))+'\n')
    (tmp_path/'control_final.json').write_text(json.dumps(dict(phase='fault', fault='original control fault')))
    result = dashboard.snapshot()
    assert result['decision']['phase'] == 'stopped' and result['decision']['action'] == action
    assert result['control']['fault'] == 'original control fault'


def test_dashboard_serves_both_wrists_independently(monkeypatch, tmp_path):
    import cv2
    import hexfellow_deploy.dashboard as module
    from urllib.error import HTTPError
    servers=[]
    original=module.ThreadingHTTPServer
    def server(*args,**kwargs):
        value=original(*args,**kwargs);servers.append(value);return value
    monkeypatch.setattr(module,'ThreadingHTTPServer',server)
    class Topic:
        name='test'
        def __init__(self,value):self.value=value
        def get(self,**kwargs):return self.value
    wrists={side+'_wrist':Topic(dict(rgb=np.full((24,32,3),level,np.uint8),received_s=time.monotonic()))
            for side,level in [('left',35),('right',210)]}
    dashboard=DashboardComponent('dashboard',Topic({}),Topic({}),Topic(None),port=0,wrist_topics=wrists)
    thread=threading.Thread(target=dashboard.run)
    thread.start()
    try:
        until=time.monotonic()+2.
        while not dashboard.ready and time.monotonic()<until:time.sleep(.005)
        assert dashboard.ready
        base=f'http://127.0.0.1:{servers[0].server_port}'
        with urlopen(base+'/status',timeout=1.) as response:
            assert set(json.load(response)['wrists'])==set(wrists)
        for side,level in [('left',35),('right',210)]:
            wrists[side+'_wrist'].value['received_s']=time.monotonic()
            with urlopen(base+f'/{side}_wrist.jpg',timeout=1.) as response:
                image=cv2.imdecode(np.frombuffer(response.read(),np.uint8),cv2.IMREAD_COLOR)
                assert abs(float(image.mean())-level)<2
        wrists['left_wrist'].value['received_s']-=1.
        with pytest.raises(HTTPError) as error:urlopen(base+'/left_wrist.jpg',timeout=1.)
        assert error.value.code==503
        with urlopen(base+'/right_wrist.jpg',timeout=1.) as response:assert response.status==200
    finally:
        dashboard.signal_stop();thread.join(2.);dashboard.clean_up()
    assert not thread.is_alive()
