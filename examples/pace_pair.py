import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("DEV", "PYTHON")

from tinygrad import Tensor, nn
from tinygrad.helpers import Context

def show(tag, vals):
    w = Tensor(vals).is_param_()
    opt = nn.optim.SGD([w], lr=0.1, momentum=0.0, weight_decay=0.0)
    with Context(TRAINING=1):
        for step in range(2):
            loss = w.square().sum()
            got = float(loss.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            text = " ".join(f"{float(v):.6f}" for v in w.tolist())
            print(tag, f"s{step}", "loss", f"{got:.6f}", "w", text, "dtype", w.dtype)

if __name__ == "__main__":
    show("wide", [3.0, 4.0])
    show("near", [0.2, 0.1])
