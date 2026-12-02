"""Convert models/morgan_mlp_model.pt into models/morgan_mlp_weights.npz.

The .pt file is a PyTorch checkpoint. This script reads it with the standard
library and NumPy only, so PyTorch is not needed to use the model.
"""
import collections
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "morgan_mlp_model.pt"
TARGET = ROOT / "models" / "morgan_mlp_weights.npz"


class CheckpointReader(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, *rest: ("tensor", storage, offset, tuple(size))
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if name.endswith("Storage"):
            return name
        return lambda *args, **kwargs: (name, args)

    def persistent_load(self, pid):
        return pid


def main():
    archive = zipfile.ZipFile(SOURCE)
    prefix = archive.namelist()[0].split("/")[0]
    checkpoint = CheckpointReader(io.BytesIO(archive.read(prefix + "/data.pkl"))).load()

    def to_array(tensor):
        _, storage, offset, size = tensor
        raw = np.frombuffer(archive.read(f"{prefix}/data/{storage[2]}"), dtype=np.float32)
        return raw[offset: offset + int(np.prod(size))].reshape(size)

    arrays = {name: to_array(t) for name, t in checkpoint["model_state_dict"].items()}
    arrays["target_mean"] = to_array(checkpoint["target_mean"])
    arrays["target_std"] = to_array(checkpoint["target_std"])
    np.savez(TARGET, **arrays)

    settings = {k: checkpoint[k] for k in ["input_dim", "hidden_dim", "output_dim", "dropout",
                                           "learning_rate", "weight_decay", "epochs"]}
    print("Saved", TARGET)
    print("Settings:", settings)
    print("Arrays:", {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
