from torch import nn

class TorqueEstimator(nn.Module):
  
  def __init__(self, n_joints = 14):
    super().__init__()

    # input size would be 42 (12 * 3) since we have q, qdot, and tracking error(qcmd - q)
    # I'm storing an LSTM inside the model (Long short-term memory)
    self.lstm = nn.LSTM(
      input_size = 3 * n_joints,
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

