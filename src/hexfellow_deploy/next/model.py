"""Causal torque estimators; legacy checkpoints retain their original layout."""

import torch
from torch import nn

class TorqueEstimator(nn.Module):
  
  def __init__(self, n_joints = 14, features_per_joint = 3):
    super().__init__()

    # Legacy checkpoints use q, qdot, and tracking error (14 * 3 inputs).
    # I'm storing an LSTM inside the model (Long short-term memory)
    self.lstm = nn.LSTM(
      input_size = features_per_joint * n_joints,
      hidden_size = 128,
      num_layers = 2,
      batch_first = True,
      dropout = 0.1, # applies between two lstm layer
    )

    # head converts the representation we have into joint torques
    self.head = nn.Sequential( # runs its layer in order listed
      nn.Linear(128,256), # z = Wh + b
      nn.ReLU(),
      nn.Dropout(0.1),
      nn.Linear(256, n_joints) # converts the 256 intermediate values into the 14 predicted torques
    )

  def forward(self, history):
    # history is a tensor (batch size, history_length, 3 * n_joints)
    # ex: history.shape (32, 50, 42)
    #     sequence.shape (32, 50, 128)
    # now I have 128 number representation at each 50 timestamps
    sequence, _ = self.lstm(history)

    latest = sequence[:, -1, :] # taking the final timestep for every batch with all 128 features

    # output is (batch_size, n_joints)
    return self.head(latest)


class IndependentArmTorqueEstimator(nn.Module):
    """Two independent LSTMs using only each arm's measured position/velocity.

    Input shape is (batch, history, 28), ordered [q_left, q_right,
    qdot_left, qdot_right]. Output shape is (batch, 14), left then right.
    There are no shared parameters or hidden states between arms. Joint
    interactions within an arm are retained by its seven-joint predictor.
    """

    def __init__(self):
        super().__init__()
        self.left = TorqueEstimator(n_joints=7, features_per_joint=2)
        self.right = TorqueEstimator(n_joints=7, features_per_joint=2)

    def forward(self, history):
        if history.ndim != 3 or history.shape[-1] != 28:
            raise ValueError("Independent arm inference expects (batch, history, 28).")
        left_history = torch.cat((history[..., :7], history[..., 14:21]), dim=-1)
        right_history = torch.cat((history[..., 7:14], history[..., 21:28]), dim=-1)
        return torch.cat((self.left(left_history), self.right(right_history)), dim=-1)

