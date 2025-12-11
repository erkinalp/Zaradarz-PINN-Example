# SPDX-License-Identifier: MIT
#
# Copyright (c) 2025 Zara Dar
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following restrictions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from typing import Tuple, Dict, List, Any
from muon import SingleDeviceMuonWithAuxAdam

# -------------------------------
# Problem setup: dC/dt = -k C
# -------------------------------

torch.manual_seed(42)
np.random.seed(42)


def get_device() -> torch.device:
    """Returns the best available device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DrugPINN(nn.Module):
    """
    Physics-Informed Neural Network to solve the drug concentration decay problem.
    """
    def __init__(self, hidden_layers: Tuple[int, ...] = (32, 32, 32)):
        super().__init__()
        layers = []
        in_features = 1
        for h in hidden_layers:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.Tanh())
            in_features = h
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


def true_solution(t: np.ndarray, C0: float, k: float) -> np.ndarray:
    """Computes the analytical solution C(t) = C0 * exp(-k * t)."""
    return C0 * np.exp(-k * t)


def train_drug_pinn(
    epochs: int = 4000,
    M: int = 128,
    C0: float = 10.0,
    k: float = 0.1,
    lam_bc: float = 10.0,
    t_max: float = 24.0,
    lr: float = 1e-3,
) -> Tuple[DrugPINN, np.ndarray, Dict[str, Any]]:
    """
    Trains the PINN model using the Muon optimizer for hidden weights and Adam for others.

    Args:
        epochs: Number of optimization steps.
        M: Number of collocation points per epoch.
        C0: Initial plasma concentration (mg/L).
        k: Elimination rate constant (1/hour).
        lam_bc: Weight for boundary condition loss.
        t_max: Time horizon in hours.
        lr: Learning rate for the Adam component (auxiliary). Muon uses its own default (0.02).

    Returns:
        The trained model, loss history array, and configuration dictionary.
    """
    device = get_device()
    print(f"Using device: {device}")

    model = DrugPINN().to(device)

    # Split parameters for Muon (matrices) and Adam (vectors/scalars)
    # Muon is for 2D parameters (weights of Linear layers)
    # Adam is for 1D parameters (biases) or others
    muon_params = []
    adam_params = []

    for name, param in model.named_parameters():
        if param.ndim >= 2:
            muon_params.append(param)
        else:
            adam_params.append(param)

    # Configure the MuonWithAuxAdam optimizer
    # We use the provided lr for the Adam part to match original semantics as close as possible for non-matrix params.
    # We use Muon's default 0.02 for the matrix params as it's the standard for that optimizer.
    param_groups = [
        dict(params=muon_params, use_muon=True, lr=0.02, weight_decay=0.0),
        dict(params=adam_params, use_muon=False, lr=lr, weight_decay=0.0)
    ]

    optimizer = SingleDeviceMuonWithAuxAdam(param_groups)

    loss_history = []

    # Fixed BC point at t = 0
    C0_tensor = torch.full((1, 1), float(C0), dtype=torch.float32, device=device)

    for epoch in range(epochs):
        optimizer.zero_grad()

        # Sample t in domain [0, t_max]
        t_colloc = torch.rand((M, 1), dtype=torch.float32, device=device) * t_max
        t_colloc.requires_grad_(True)
        
        # Normalize input for the model: t_norm in [0, 1]
        t_norm = t_colloc / t_max
        C_pred = model(t_norm)

        # Compute gradient w.r.t. t_norm
        dC_dt_norm = torch.autograd.grad(
            C_pred,
            t_norm,
            grad_outputs=torch.ones_like(C_pred),
            create_graph=True,
        )[0]
        
        # dC/dt = (dC/dt_norm) * (dt_norm/dt) = dC_dt_norm * (1/t_max)
        dCdt = dC_dt_norm * (1.0 / t_max)

        # Physics residual: dC/dt + k C = 0
        physics_res = dCdt + k * C_pred
        physics_loss = torch.mean(physics_res**2)

        # Boundary condition: t=0 -> t_norm=0
        t_bc_norm = torch.zeros((1, 1), dtype=torch.float32, device=device)
        C_bc = model(t_bc_norm)
        bc_loss = 0.5 * torch.mean((C_bc - C0_tensor) ** 2)

        total_loss = physics_loss + lam_bc * bc_loss
        total_loss.backward()
        optimizer.step()

        loss_history.append(total_loss.item())

        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1:5d}/{epochs} | "
                f"Total: {total_loss.item():.3e} | "
                f"Physics: {physics_loss.item():.3e} | "
                f"BC: {bc_loss.item():.3e}"
            )

    return model, np.array(loss_history), dict(
        C0=C0, k=k, lam_bc=lam_bc, M=M, t_max=t_max
    )


def plot_loss(loss_history: np.ndarray, filename: str = "drug_pinn_loss.png") -> None:
    """Plots the training loss history."""
    plt.rcParams.update({"font.size": 18})

    fig, ax = plt.subplots(figsize=(8, 5))
    # Rescale epoch axis to run from 0 to 100 for clearer visualization
    epochs_scaled = np.linspace(0.0, 100.0, len(loss_history))
    
    # Use semilogy to see details of the loss decrease
    ax.semilogy(epochs_scaled, loss_history, color="black", linewidth=2)
    
    ax.set_xlabel("Epoch (0–100)")
    ax.set_ylabel("Loss (Log Scale)")
    ax.set_title("Training Loss")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def create_animation(
    model: nn.Module,
    config: Dict[str, Any],
    filename: str = "drug_pinn_concentration.gif",
    duration_seconds: float = 5.0,
    fps: int = 25,
) -> None:
    """Creates an animation of the drug concentration prediction vs ground truth."""
    C0 = config["C0"]
    k = config["k"]
    t_max = config["t_max"]

    device = next(model.parameters()).device
    model.eval()

    # Time grid for evaluation
    t_np = np.linspace(0.0, t_max, 200)
    # Normalize time for inference
    t_norm = torch.tensor(t_np.reshape(-1, 1) / t_max, dtype=torch.float32, device=device)

    with torch.no_grad():
        C_pred_np = model(t_norm).cpu().numpy().flatten()

    # Ground truth scatter points (static)
    t_gt = np.linspace(0.0, t_max, 25)
    C_gt = true_solution(t_gt, C0, k)

    plt.rcParams.update({"font.size": 18})
    fig, ax = plt.subplots(figsize=(8, 5))

    # Static ground-truth scatter
    scatter_gt = ax.scatter(t_gt, C_gt, color="blue", label="Ground truth", s=40)

    # Line for NN prediction, updated over time
    (line_pred,) = ax.plot([], [], color="red", linewidth=2, label="PINN prediction")

    # Moving marker on predicted curve
    (marker_pred,) = ax.plot([], [], "ro", markersize=8)

    ax.set_xlim(0.0, t_max)
    ax.set_ylim(0.0, 1.1 * C0)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Concentration (mg/L)")
    ax.set_title("Drug Concentration Decay")
    ax.legend()
    ax.grid(False)

    # Adjust layout to prevent label cutoff
    fig.tight_layout()

    total_frames = int(duration_seconds * fps)

    def init():
        line_pred.set_data([], [])
        marker_pred.set_data([], [])
        return line_pred, marker_pred, scatter_gt

    def update(frame):
        # Fraction of time covered
        frac = frame / (total_frames - 1)
        idx = max(1, int(frac * (len(t_np) - 1)))

        t_seg = t_np[:idx]
        C_seg = C_pred_np[:idx]

        line_pred.set_data(t_seg, C_seg)

        # Matplotlib expects sequences, not scalars
        marker_pred.set_data([t_np[idx - 1]], [C_pred_np[idx - 1]])

        return line_pred, marker_pred, scatter_gt

    anim = FuncAnimation(
        fig,
        update,
        frames=total_frames,
        init_func=init,
        blit=True,
        interval=1000.0 / fps,
    )

    writer = PillowWriter(fps=fps)
    anim.save(filename, writer=writer)
    plt.close(fig)


def main():
    model, loss_history, config = train_drug_pinn()
    plot_loss(loss_history)
    create_animation(model, config)
    print("Training loss plot saved as 'drug_pinn_loss.png'.")
    print("Concentration animation saved as 'drug_pinn_concentration.gif'.")


if __name__ == "__main__":
    main()
