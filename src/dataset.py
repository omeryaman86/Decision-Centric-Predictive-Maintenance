import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)

        if self.X.ndim != 3:
            raise ValueError("X must be a 3D tensor.")

        if self.X.numel() == 0:
            raise ValueError("X cannot be empty.")

        if not torch.isfinite(self.X).all():
            raise ValueError("X contains NaN or Inf values.")

        if y is not None:
            if len(X) != len(y):
                raise ValueError(
                    f"X and y must have the same length. Got {len(X)} and {len(y)}."
                )

            self.y = torch.tensor(y, dtype=torch.float32)

            if self.y.ndim != 1:
                raise ValueError("y must be a 1D tensor.")

            if not torch.isfinite(self.y).all():
                raise ValueError("y contains NaN or Inf values.")
        else:
            self.y = None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        if self.y is None:
            return self.X[index]

        return self.X[index], self.y[index]