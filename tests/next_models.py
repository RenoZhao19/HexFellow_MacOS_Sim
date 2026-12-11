"""Synthetic NEXT checkpoints for tests: a real record and real shapes, weights that mean nothing."""
import torch

from hexfellow_deploy.next.checkpoint import HEXFELLOW_JOINT_NAMES, MOTION_DIRECTION_THRESHOLD_RAD_S, SUITE_SCHEMAS
from hexfellow_deploy.next.model import IndependentArmTorqueEstimator


def synthetic_checkpoint(schema=3, history=4, zero=False, train=(), **changes):
    """The dictionary train_suite saves for `schema`, untrained; `zero` makes it predict 0 Nm.

    `train` lists the recordings it claims to be trained on; `changes` overwrite fields,
    for example to make a file a loader must refuse.
    """
    architecture, order = SUITE_SCHEMAS[schema]
    model = IndependentArmTorqueEstimator(features_per_joint=len(order))
    if zero:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
    data = dict(schema_version=schema, model_architecture=architecture, feature_order=list(order), n_joints=14,
                joint_names=list(HEXFELLOW_JOINT_NAMES), history=history, sample_interval_s=.01,
                target='tau_motor', target_units='Nm', epoch=0, model_state_dict=model.state_dict(),
                input_mean=torch.zeros(14*len(order)), input_scale=torch.ones(14*len(order)),
                dataset_splits=dict(train=[dict(path=path, sha256='') for path in train]),
                test_fixture='SYNTHETIC WEIGHTS: NOT FOR ROBOT USE')
    if schema in (5, 6):
        data['motion_direction_threshold_rad_s'] = MOTION_DIRECTION_THRESHOLD_RAD_S
    return {**data, **changes}
