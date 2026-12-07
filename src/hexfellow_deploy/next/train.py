from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .model import TorqueEstimator


DATA_PATH = Path(
    "runs/next_motion_20261128_014110/plant/next_data.npz"
)
VAL_PATH = None  # Later: Path("runs/another_run/plant/next_data.npz")

HISTORY = 50
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 1e-3


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        if 'valid_mask' in data and (data['valid_mask'].shape != data['time_s'].shape or not data['valid_mask'].all()):
            raise ValueError('Invalid recording rows; export split valid episodes before training')
        if 'q_ref' in data and not np.array_equal(data['q_ref'], data['q_cmd']):
            raise ValueError('q_cmd must equal the recorded MIT q_ref')
        q = data["q"].astype(np.float32)
        qdot = data["qdot"].astype(np.float32)
        q_cmd = data["q_cmd"].astype(np.float32)
        torque = data["tau_motor"].astype(np.float32)
        time_s = data["time_s"]
        joint_names = data["joint_names"].astype(str).tolist()

    arrays = (q, qdot, q_cmd, torque)
    if q.ndim != 2 or any(a.shape != q.shape for a in arrays):
        raise ValueError("All joint arrays must have matching (N, joints) shapes.")
    if q.shape[1] != len(joint_names):
        raise ValueError("Joint names do not match the data.")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Recording contains NaN or infinite values.")
    if (
        time_s.shape != (len(q),)
        or len(time_s) < 2
        or not np.allclose(np.diff(time_s), 0.01, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected regularly sampled 100 Hz data.")

    features = np.concatenate([q, qdot, q_cmd - q], axis=1)
    return features, torque, joint_names


class WindowDataset(Dataset):
    def __init__(self, features, torque):
        if len(features) < HISTORY:
            raise ValueError("Each data split needs at least 50 samples.")

        # into tensors
        self.features = torch.from_numpy(features.astype(np.float32))
        self.torque = torch.from_numpy(torque.astype(np.float32))

    # Gets how many window is available
    def __len__(self):
        return len(self.features) - HISTORY + 1

    # get one window
    def __getitem__(self, index):
        end = index + HISTORY

        # Input: 50 timesteps. Target: torque at the last timestep.
        return self.features[index:end], self.torque[end - 1]

# One complete pass through the entire training dataset
def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_squared_error = 0.0
    total_values = 0

    with torch.set_grad_enabled(training):
        # input is a batch of 32 windows(32, 50, 42), target is the 32 torque info for each window (32, 14)
        # target is where we want to predict
        for inputs, targets in loader:
            if training:
                # clear gradients left over from the previous batch
                optimizer.zero_grad()

            # feed in the whole batch (32, 50, 42) and produce a (32, 14) torque prediction
            predictions = model(inputs)

            # measure how far the prediction is from the recorded answer
            # each window generate 14 squared errors
            # Batch MSE = (32 * 14 squared errors)/448 this 
            loss = torch.nn.functional.mse_loss(predictions, targets)

            if not torch.isfinite(loss):
                raise ValueError("Loss became NaN or infinite.")

            if training:
                # calculate gradients, how weights affect the error
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                    error_if_nonfinite=True,
                )
                # use these gradient to adjust the weight
                optimizer.step()

            # Weight by the number of values, including a smaller last batch.
            # .numel() number of elements in the tensor
            # loss is just one number but represented in tensor so use .item()
            total_squared_error += loss.item() * targets.numel()
            total_values += targets.numel()
    
    # This is the Epoch MSE where sum of all squared error across all training windows and joints
    # total # of all training windows * 14 
    return total_squared_error / total_values

def main():
    torch.manual_seed(0)

    features, torque, joint_names = load_episode(DATA_PATH)

    if VAL_PATH is None:
        # Split RAW measurements before building overlapping windows.
        cut = int(0.8 * len(features))
        train_x, train_y = features[:cut], torque[:cut]
        val_x, val_y = features[cut:], torque[cut:]
        validation_source = f"Last 20% of {DATA_PATH}"
        print("Using same-run validation: a debugging check.")
    else:
        if DATA_PATH.resolve() == VAL_PATH.resolve():
            raise ValueError("Training and validation must use different files.")

        train_x, train_y = features, torque
        val_x, val_y, val_names = load_episode(VAL_PATH)

        if val_names != joint_names:
            raise ValueError("Training and validation joint order must match.")

        validation_source = str(VAL_PATH)

    # Learn normalization from TRAINING data only.
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-6] = 1.0  # Avoid dividing by zero for constant features.

    train_data = WindowDataset((train_x - mean) / scale, train_y)
    val_data = WindowDataset((val_x - mean) / scale, val_y)

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model = TorqueEstimator(n_joints=len(joint_names))
    # AdamW is the optimization algorithm we chose
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-6
    )

    output = Path("runs") / datetime.now().strftime(
        "next_training_%Y%m%d_%H%M%S_%f"
    )
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / "best.pt"

    print(f"Training windows: {len(train_data)}")
    print(f"Validation windows: {len(val_data)}")
    print(f"Training batches per epoch: {len(train_loader)}")

    best_val_mse = float("inf")

    for epoch in range(1, EPOCHS + 1):
        # After processing all the training batches it return 
        # one number: the average suared prediction error
        train_mse = run_epoch(model, train_loader, optimizer)
        val_mse = run_epoch(model, val_loader)

        print(
            f"Epoch {epoch:03d} | "
            f"train RMSE: {train_mse ** 0.5:.4f} Nm | "
            f"val RMSE: {val_mse ** 0.5:.4f} Nm"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_mean": torch.from_numpy(mean),
                    "input_scale": torch.from_numpy(scale),
                    "n_joints": len(joint_names),
                    "joint_names": joint_names,
                    "history": HISTORY,
                    "sample_interval_s": 0.01,
                    "feature_order": ["q", "qdot", "q_cmd_minus_q"],
                    "target": "tau_motor",
                    "target_units": "Nm",
                    "epoch": epoch,
                    "val_mse": val_mse,
                    "training_source": str(DATA_PATH),
                    "validation_source": validation_source,
                },
                checkpoint_path,
            )

    print(f"Best validation RMSE: {best_val_mse ** 0.5:.4f} Nm")
    print(f"Saved model: {checkpoint_path}")


if __name__ == "__main__":
    main()