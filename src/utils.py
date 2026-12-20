import math
import os
import tempfile

from numbers import Integral, Real
from pathlib import Path

import torch


class EarlyStopping:
    def __init__(
        self,
        patience=5,
        min_delta=1e-4,
        save_path=None,
        verbose=True,
    ):
        if isinstance(patience, bool) or not isinstance(
            patience, Integral
        ):
            raise TypeError("patience must be an integer")

        if patience < 1:
            raise ValueError("patience must be positive")

        if isinstance(min_delta, bool) or not isinstance(
            min_delta, Real
        ):
            raise TypeError("min_delta must be a real number")

        min_delta = float(min_delta)

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError(
                "min_delta must be finite and nonnegative"
            )

        self.patience = int(patience)
        self.min_delta = min_delta
        self.save_path = save_path
        self.verbose = verbose

        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(
        self,
        val_loss,
        model,
        epoch=None,
        config_dict=None,
    ):
        if isinstance(val_loss, bool) or not isinstance(
            val_loss, Real
        ):
            raise TypeError("val_loss must be a real number")

        val_loss = float(val_loss)

        if not math.isfinite(val_loss) or val_loss < 0:
            raise ValueError(
                "val_loss must be finite and nonnegative"
            )

        if val_loss < self.best_loss - self.min_delta:

            if self.save_path is not None:
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "best_loss": val_loss,
                }

                if epoch is not None:
                    checkpoint["epoch"] = epoch

                if config_dict is not None:
                    checkpoint["config"] = config_dict

                self._save_checkpoint(checkpoint)

            self.best_loss = val_loss
            self.counter = 0

            if self.save_path is not None and self.verbose:
                print(
                    f"Validation improved. "
                    f"Saving model (loss={self.best_loss:.4f})"
                )

            return

        self.counter += 1

        if self.verbose:
            print(
                f"No improvement. "
                f"Counter: {self.counter}/{self.patience}"
            )

        if self.counter >= self.patience:
            self.early_stop = True

            if self.verbose:
                print("Early stopping triggered.")

    def _save_checkpoint(self, checkpoint):
        path = Path(self.save_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fd, temp_path = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        os.close(fd)

        try:
            torch.save(checkpoint, temp_path)
            os.replace(temp_path, path)

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)