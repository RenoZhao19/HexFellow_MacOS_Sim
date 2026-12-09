import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    'collect_next_plans', Path(__file__).resolve().parents[1]/'scripts/collect_next_plans.py')
plans = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plans)


def plan():
    home, away = [.3]+[0.]*14, [.3]+[.4]*14
    return dict(name='multi', duration_s=12., segments=[
        dict(start_s=2., duration_s=4., initial=list(home), target=list(away)),
        dict(start_s=6.3, duration_s=4., initial=list(away), target=list(home))])


def test_a_plan_moves_all_joints_together_and_returns():
    row = plan()
    plans.check_plan(row)
    middle, speed, _ = plans.sample(row, 4.)
    assert np.allclose(middle[1:], .2) and np.allclose(speed[1:], 2.1875*.4/4.)
    assert np.allclose(plans.sample(row, 12.)[0], row['segments'][0]['initial'])


@pytest.mark.parametrize('change, message', [
    (lambda p: p['segments'].clear(), 'at least one'),
    (lambda p: p['segments'].pop(), 'end at its starting'),
    (lambda p: p['segments'][1]['initial'].__setitem__(3, .1), 'does not start where'),
    (lambda p: p['segments'][1].update(start_s=5.), 'overlap'),
    (lambda p: p['segments'][0].update(target=[.31]+[.4]*14), 'lift'),
    (lambda p: p['segments'][0].update(target=[.3]+[np.nan]*14), 'finite'),
    (lambda p: p.update(duration_s=8.), 'shorter'),
])
def test_a_broken_plan_is_refused(change, message):
    row = plan()
    change(row)
    with pytest.raises(ValueError, match=message):
        plans.check_plan(row)
