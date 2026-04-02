from __future__ import annotations

import sys
from pathlib import Path

import torch
from spikingjelly.activation_based import functional

PROJECT_PARENT = Path(__file__).resolve().parent.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from codex_v1.models.hybrid_model import OpticalSpikingResNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OpticalSpikingResNet(input_channels=3, num_classes=9, time_steps=4, optical_size=32).to(device)
    x = torch.rand(4, 3, 32, 32, device=device)
    logits, aux = model(x, return_aux=True)
    print("logits", tuple(logits.shape))
    print("gate_shape", tuple(aux["mode_gates"].shape))
    print("w0", [round(float(v), 4) for v in aux["w0"]])
    functional.reset_net(model)


if __name__ == "__main__":
    main()
