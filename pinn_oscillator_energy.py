# -*- coding: utf-8 -*-
"""
@author: Noor Muhammad
"""
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Energy‑Constrained PINN for Driven Damped Oscillator – High‑Accuracy Version
Fixes: larger network, more collocation points, robust L‑BFGS, no hanging.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import hilbert
import warnings
warnings.filterwarnings("ignore")


# ------------------------------
# 1. Exact solution & Network
# ------------------------------
def analytical_solution(t_arr, zeta, wd, f0, x0, v0):
    w = np.sqrt(1 - zeta**2)
    A = f0 / np.sqrt((1 - wd**2)**2 + (2*zeta*wd)**2)
    delta = np.arctan2(2*zeta*wd, 1 - wd**2)
    C1 = x0 - A * np.cos(delta)
    C2 = (v0 + zeta*C1 - A*wd*np.sin(delta)) / w
    return np.exp(-zeta*t_arr) * (C1 * np.cos(w*t_arr) + C2 * np.sin(w*t_arr)) + A * np.cos(wd*t_arr - delta)

class PINN(nn.Module):
    def __init__(self, input_dim=1, hidden_layers=6, neurons=256):
        super().__init__()
        layers = []
        for i in range(hidden_layers):
            layers.append(nn.Linear(input_dim if i==0 else neurons, neurons))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(neurons, 1))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    def forward(self, t):
        return self.net(t)

def compute_loss(model, t, zeta, wd, f0, x0, v0, use_energy=True,
                 lambda_ode=10.0, lambda_ic=10.0, lambda_energy=1.0):
    t = t.clone().detach().requires_grad_(True)
    x = model(t)
    dx = grad(x, t, grad_outputs=torch.ones_like(x), create_graph=True)[0]
    ddx = grad(dx, t, grad_outputs=torch.ones_like(dx), create_graph=True)[0]
    residual = ddx + 2*zeta*dx + x - f0*torch.cos(wd*t)
    l_ode = torch.mean(residual**2)

    t0 = torch.zeros(1,1, requires_grad=True)
    x0_pred = model(t0)
    dx0_pred = grad(x0_pred, t0, grad_outputs=torch.ones_like(x0_pred), create_graph=True)[0]
    l_ic = (x0_pred - x0)**2 + (dx0_pred - v0)**2

    loss = lambda_ode * l_ode + lambda_ic * l_ic
    l_energy = torch.tensor(0.0)
    if use_energy:
        integrand = f0*torch.cos(wd*t)*dx - 2*zeta*dx**2
        integral = torch.trapezoid(integrand.squeeze(), t.squeeze())
        l_energy = integral**2
        loss += lambda_energy * l_energy
    return loss, l_ode, l_ic, l_energy

def train_pinn(model, t_data, zeta, wd, f0, x0, v0, use_energy=True,
               epochs_adam=20000, lbfgs_iters=100, lr=1e-3,
               lambda_ode=10.0, lambda_ic=10.0, lambda_energy=1.0, verbose=True):
    t_tensor = torch.tensor(t_data, dtype=torch.float32).view(-1,1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2000)  # <-- fixed

    for epoch in range(epochs_adam):
        optimizer.zero_grad()
        loss, _, _, _ = compute_loss(model, t_tensor, zeta, wd, f0, x0, v0,
                                     use_energy, lambda_ode, lambda_ic, lambda_energy)
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        if verbose and (epoch % 5000 == 0 or epoch == epochs_adam-1):
            print(f"  Adam {epoch:5d}: loss {loss.item():.2e}")

    # L-BFGS refinement 
    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), history_size=50,
                                        max_iter=10, tolerance_grad=1e-12,
                                        line_search_fn="strong_wolfe")
    best_loss = float('inf')
    for i in range(lbfgs_iters):
        def closure():
            optimizer_lbfgs.zero_grad()
            loss_val, _, _, _ = compute_loss(model, t_tensor, zeta, wd, f0, x0, v0,
                                             use_energy, lambda_ode, lambda_ic, lambda_energy)
            loss_val.backward()
            return loss_val
        loss_val = optimizer_lbfgs.step(closure)
        if loss_val is not None:
            current_loss = loss_val.item()
            if verbose and i % 20 == 0:
                print(f"  L-BFGS {i:3d}: loss {current_loss:.2e}")
            if current_loss < best_loss:
                best_loss = current_loss
            else:
                break
        else:
            if verbose:
                print(f"  L-BFGS {i:3d}: no improvement, stopping.")
            break
    return model

# ------------------------------
# 2. Forward problem (Fig.1)
# ------------------------------
print("=== 1. Forward problem ===")
torch.manual_seed(42); np.random.seed(42)
zeta_fwd, wd_fwd, f0_fwd = 0.1, 1.2, 1.0
x0_fwd, v0_fwd = 1.0, 0.0
Tmax_fwd, Nf_fwd = 20.0, 5000
t_fwd = np.linspace(0, Tmax_fwd, Nf_fwd)

model_fwd = PINN(neurons=256)
model_fwd = train_pinn(model_fwd, t_fwd, zeta_fwd, wd_fwd, f0_fwd, x0_fwd, v0_fwd,
                       use_energy=True, epochs_adam=20000, lbfgs_iters=100,
                       lambda_ode=10.0, lambda_ic=10.0, lambda_energy=1.0)

t_eval = np.linspace(0, Tmax_fwd, 2000)
with torch.no_grad():
    x_pred = model_fwd(torch.tensor(t_eval, dtype=torch.float32).view(-1,1)).numpy().flatten()
x_exact = analytical_solution(t_eval, zeta_fwd, wd_fwd, f0_fwd, x0_fwd, v0_fwd)

mse = np.mean((x_pred - x_exact)**2)
l2_rel = np.linalg.norm(x_pred - x_exact) / np.linalg.norm(x_exact)
max_err = np.max(np.abs(x_pred - x_exact))
print(f"Forward errors: MSE={mse:.2e}, Rel L2={l2_rel:.2e}, Max err={max_err:.2e}")

fig1 = plt.figure(figsize=(8,5))
gs = GridSpec(2,1, height_ratios=[3,1])
ax1 = plt.subplot(gs[0])
ax1.plot(t_eval, x_exact, 'r--', label='Exact')
ax1.plot(t_eval, x_pred, 'b-', alpha=0.7, label='PINN (energy)')
ax1.set_ylabel('x(τ)'); ax1.legend(); ax1.set_title(f'Forward: ζ={zeta_fwd}, ωd={wd_fwd}')
ax2 = plt.subplot(gs[1])
ax2.plot(t_eval, np.abs(x_pred - x_exact), 'k')
ax2.set_xlabel('τ'); ax2.set_ylabel('|Error|')
plt.tight_layout(); plt.savefig('Fig1_forward.pdf'); plt.close()

# ------------------------------
# 3. Ablation study (Fig.3) 
# ------------------------------
print("\n=== 2. Ablation study (energy on/off) ===")
torch.manual_seed(42)
zeta_ab, wd_ab, f0_ab = 0.2, 1.2, 1.0
x0_ab, v0_ab = 1.0, 0.0
Tmax_ab, Nf_ab = 50.0, 8000
t_ab = np.linspace(0, Tmax_ab, Nf_ab)

# Without energy
print("Training without energy constraint...")
model_noE = PINN(neurons=256)
model_noE = train_pinn(model_noE, t_ab, zeta_ab, wd_ab, f0_ab, x0_ab, v0_ab,
                       use_energy=False, epochs_adam=15000, lbfgs_iters=80,
                       lambda_ode=10.0, lambda_ic=10.0, verbose=True)

# With energy
print("\nTraining with energy constraint...")
torch.manual_seed(42)
model_withE = PINN(neurons=256)
model_withE = train_pinn(model_withE, t_ab, zeta_ab, wd_ab, f0_ab, x0_ab, v0_ab,
                         use_energy=True, epochs_adam=15000, lbfgs_iters=80,
                         lambda_ode=10.0, lambda_ic=10.0, lambda_energy=1.0, verbose=True)

# Evaluation
t_eval_ab = np.linspace(0, Tmax_ab, 3000)
with torch.no_grad():
    x_noE   = model_noE(torch.tensor(t_eval_ab, dtype=torch.float32).view(-1,1)).numpy().flatten()
    x_withE = model_withE(torch.tensor(t_eval_ab, dtype=torch.float32).view(-1,1)).numpy().flatten()
x_exact_ab = analytical_solution(t_eval_ab, zeta_ab, wd_ab, f0_ab, x0_ab, v0_ab)

# Phase error via Hilbert
phase_exact = np.unwrap(np.angle(hilbert(x_exact_ab)))
phase_noE   = np.unwrap(np.angle(hilbert(x_noE)))
phase_withE = np.unwrap(np.angle(hilbert(x_withE)))
err_phase_noE = np.abs(phase_noE[-1] - phase_exact[-1])
err_phase_withE = np.abs(phase_withE[-1] - phase_exact[-1])

# Energy drift
dt_ab = t_eval_ab[1] - t_eval_ab[0]
E_exact = 0.5*(np.gradient(x_exact_ab, dt_ab)**2 + x_exact_ab**2)
E_noE   = 0.5*(np.gradient(x_noE, dt_ab)**2 + x_noE**2)
E_withE = 0.5*(np.gradient(x_withE, dt_ab)**2 + x_withE**2)
drift_noE   = np.abs(E_noE[-1] - E_noE[0] - (E_exact[-1] - E_exact[0]))
drift_withE = np.abs(E_withE[-1] - E_withE[0] - (E_exact[-1] - E_exact[0]))
l2_noE   = np.linalg.norm(x_noE - x_exact_ab) / np.linalg.norm(x_exact_ab)
l2_withE = np.linalg.norm(x_withE - x_exact_ab) / np.linalg.norm(x_exact_ab)

print("\n--- Ablation results ---")
print(f"{'Model':<12} {'Phase error':<15} {'Energy drift':<15} {'Rel L2 error':<15}")
print(f"{'No energy':<12} {err_phase_noE:<15.2e} {drift_noE:<15.2e} {l2_noE:<15.2e}")
print(f"{'With energy':<12} {err_phase_withE:<15.2e} {drift_withE:<15.2e} {l2_withE:<15.2e}")

fig3, (ax3a, ax3b) = plt.subplots(2,1, figsize=(8,6))
ax3a.plot(t_eval_ab, x_exact_ab, 'k', label='Exact', linewidth=1.5)
ax3a.plot(t_eval_ab, x_noE, 'r--', label='PINN w/o energy')
ax3a.plot(t_eval_ab, x_withE, 'b-', alpha=0.7, label='PINN w/ energy')
ax3a.set_ylabel('x(τ)'); ax3a.legend()
ax3b.semilogy(t_eval_ab, np.abs(phase_noE - phase_exact), 'r', label='w/o energy')
ax3b.semilogy(t_eval_ab, np.abs(phase_withE - phase_exact), 'b', label='w/ energy')
ax3b.set_xlabel('τ'); ax3b.set_ylabel('Phase error (rad)'); ax3b.legend()
plt.tight_layout(); plt.savefig('Fig3_ablation.pdf'); plt.close()

# ------------------------------
# 4. Parametric resonance surrogate (Fig.2)
# ------------------------------
print("\n=== 3. Parametric resonance surrogate ===")
class ParamPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 1)
        )
    def forward(self, t, wd):
        return self.net(torch.cat([t, wd], dim=1))

def train_param_surrogate(zeta, f0, x0, v0, Tmax, n_colloc=8000, epochs=10000):
    t_data = torch.rand(n_colloc, 1) * Tmax
    wd_data = torch.rand(n_colloc, 1) * 1.5 + 0.5
    model = ParamPINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2000)  # <-- fixed
    for epoch in range(epochs):
        optimizer.zero_grad()
        t = t_data.clone().detach().requires_grad_(True)
        wd = wd_data
        x = model(t, wd)
        dx = grad(x, t, grad_outputs=torch.ones_like(x), create_graph=True)[0]
        ddx = grad(dx, t, grad_outputs=torch.ones_like(dx), create_graph=True)[0]
        residual = ddx + 2*zeta*dx + x - f0*torch.cos(wd*t)
        l_ode = torch.mean(residual**2)
        t0 = torch.zeros(1,1, requires_grad=True)
        wd0 = torch.ones(1,1) * 0.5
        x0_pred = model(t0, wd0)
        dx0_pred = grad(x0_pred, t0, grad_outputs=torch.ones_like(x0_pred), create_graph=True)[0]
        l_ic = (x0_pred - x0)**2 + (dx0_pred - v0)**2
        loss = 10*l_ode + 10*l_ic
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        if epoch % 2000 == 0:
            print(f"  Param epoch {epoch:4d}: loss {loss.item():.2e}")
    return model

zeta_res, f0_res = 0.2, 1.0
x0_res, v0_res = 0.0, 0.0
Tmax_res = 30.0
model_res = train_param_surrogate(zeta_res, f0_res, x0_res, v0_res, Tmax_res,
                                  n_colloc=8000, epochs=10000)

wd_sweep = np.linspace(0.5, 2.0, 40)
amps = []
t_eval_res = np.linspace(0, Tmax_res, 2000)[:, None]
for wd_val in wd_sweep:
    t_tens = torch.tensor(t_eval_res, dtype=torch.float32)
    wd_tens = torch.full_like(t_tens, wd_val)
    with torch.no_grad():
        x_vals = model_res(t_tens, wd_tens).numpy().flatten()
    amp = (np.max(x_vals[-400:]) - np.min(x_vals[-400:]))/2
    amps.append(amp)

A_exact = f0_res / np.sqrt((1 - wd_sweep**2)**2 + (2*zeta_res*wd_sweep)**2)
plt.figure()
plt.plot(wd_sweep, A_exact, 'r--', label='Exact')
plt.plot(wd_sweep, amps, 'bo-', label='PINN surrogate')
plt.xlabel('ωd'); plt.ylabel('Amplitude')
plt.legend(); plt.title('Resonance curve')
plt.savefig('Fig2_resonance.pdf'); plt.close()
print(f"Max amplitude error: {np.max(np.abs(amps - A_exact)):.2e}")

# ------------------------------
# 5. Inverse problem (Fig.4)
# ------------------------------
print("\n=== 4. Inverse problem (damping estimation) ===")
zeta_true = 0.3
wd_inv, f0_inv = 1.2, 1.0
x0_inv, v0_inv = 0.0, 0.0
Tmax_inv = 20.0
t_obs = np.linspace(0, Tmax_inv, 201)
x_clean = analytical_solution(t_obs, zeta_true, wd_inv, f0_inv, x0_inv, v0_inv)
noise = 0.05 * np.max(np.abs(x_clean)) * np.random.randn(len(t_obs))
x_noisy = x_clean + noise

zeta_est = torch.tensor([0.1], requires_grad=True)
model_inv = PINN(neurons=128)  # smaller for speed
params = list(model_inv.parameters()) + [zeta_est]
optimizer_inv = torch.optim.Adam(params, lr=1e-3)

t_colloc = torch.linspace(0, Tmax_inv, 4000).view(-1,1)
t_obs_t = torch.tensor(t_obs, dtype=torch.float32).view(-1,1)
x_obs_t = torch.tensor(x_noisy, dtype=torch.float32).view(-1,1)

zeta_history = []
for epoch in range(12000):
    optimizer_inv.zero_grad()
    t_c = t_colloc.clone().detach().requires_grad_(True)
    x_c = model_inv(t_c)
    dx_c = grad(x_c, t_c, grad_outputs=torch.ones_like(x_c), create_graph=True)[0]
    ddx_c = grad(dx_c, t_c, grad_outputs=torch.ones_like(dx_c), create_graph=True)[0]
    residual = ddx_c + 2*zeta_est*dx_c + x_c - f0_inv*torch.cos(wd_inv*t_c)
    l_ode = torch.mean(residual**2)

    t0 = torch.zeros(1,1, requires_grad=True)
    x0_pred = model_inv(t0)
    dx0_pred = grad(x0_pred, t0, grad_outputs=torch.ones_like(x0_pred), create_graph=True)[0]
    l_ic = (x0_pred - x0_inv)**2 + (dx0_pred - v0_inv)**2

    x_pred_obs = model_inv(t_obs_t)
    l_data = torch.mean((x_pred_obs - x_obs_t)**2)

    integrand = f0_inv*torch.cos(wd_inv*t_c)*dx_c - 2*zeta_est*dx_c**2
    integral = torch.trapezoid(integrand.squeeze(), t_c.squeeze())
    l_energy = integral**2

    loss = 10*l_ode + 10*l_ic + 100*l_data + 0.1*l_energy
    loss.backward()
    optimizer_inv.step()
    zeta_history.append(zeta_est.item())
    if epoch % 2000 == 0:
        print(f"  Inv epoch {epoch:4d}: ζ = {zeta_est.item():.4f}, loss = {loss.item():.2e}")

print(f"True ζ = {zeta_true:.3f}, Estimated ζ = {zeta_est.item():.3f}, error = {100*abs(zeta_est.item()-zeta_true)/zeta_true:.2f}%")

plt.figure()
plt.plot(zeta_history, 'b-')
plt.axhline(zeta_true, color='r', linestyle='--', label='True ζ')
plt.xlabel('Epoch'); plt.ylabel('ζ'); plt.legend()
plt.title('Inverse problem: damping estimation')
plt.savefig('Fig4_inverse.pdf'); plt.close()

print("\n=== All figures saved: Fig1_forward.pdf, Fig2_resonance.pdf, Fig3_ablation.pdf, Fig4_inverse.pdf ===")