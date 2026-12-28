"""Heat equation on a cube: FEM reference, inverse PINN for alpha, timing."""
import json, time
import numpy as np, scipy.sparse as sp, torch
from scipy.sparse.linalg import cg

torch.manual_seed(0); rng = np.random.default_rng(0)
ALPHA, L, T_END, PI = 3e-6, 0.0173, 10.0, np.pi   # true alpha is hidden from the PINN
K0 = T_END / L**2                                  # converts alpha to nondimensional form
exact = lambda X: np.prod(np.sin(PI * X[:, :3]), 1) * np.exp(-3 * PI**2 * ALPHA * K0 * X[:, 3])

# FEM: trilinear elements, Crank-Nicolson in time
def fem(n=32, steps=100):
    h = 1 / n
    M1 = sp.diags([1, 4, 1], [-1, 0, 1], (n - 1, n - 1)) * h / 6
    S1 = sp.diags([-1, 2, -1], [-1, 0, 1], (n - 1, n - 1)) / h
    k3 = lambda a, b, c: sp.kron(sp.kron(a, b), c)
    M = k3(M1, M1, M1)
    S = k3(S1, M1, M1) + k3(M1, S1, M1) + k3(M1, M1, S1)
    half = 0.5 / steps * ALPHA * K0 * S
    A, B = (M + half).tocsr(), (M - half).tocsr()
    x = np.sin(PI * np.arange(1, n) * h)
    u = np.einsum("i,j,k->ijk", x, x, x).ravel()
    for _ in range(steps):
        u = cg(A, B @ u, x0=u, rtol=1e-8)[0]
    return u, np.einsum("i,j,k->ijk", x, x, x).ravel() * np.exp(-3 * PI**2 * ALPHA * K0)

t0 = time.perf_counter(); u_fem, u_true = fem(); fem_s = time.perf_counter() - t0

# PINN: initial and boundary conditions are built into the output
net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(),
                          torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
def model(X):
    x, t = X[:, :3], X[:, 3:]
    return torch.sin(PI * x).prod(1, keepdim=True) + t * (x * (1 - x) * 4).prod(1, keepdim=True) * net(X)

log_a = torch.nn.Parameter(torch.tensor(float(np.log(1e-6))))   # deliberately wrong start
Xs = rng.random((200, 4))                                       # 200 mock sensor readings
ys = torch.tensor(exact(Xs) + 0.005 * rng.standard_normal(200), dtype=torch.float32)[:, None]
Xs = torch.tensor(Xs, dtype=torch.float32)

def loss_fn(X):
    X.requires_grad_(True)
    g = torch.autograd.grad(model(X).sum(), X, create_graph=True)[0]
    lap = sum(torch.autograd.grad(g[:, i].sum(), X, create_graph=True)[0][:, i] for i in range(3))
    res = g[:, 3] - torch.exp(log_a) * K0 * lap
    return (res**2).mean() + 100 * ((model(Xs) - ys)**2).mean()

opt = torch.optim.Adam([{"params": net.parameters(), "lr": 3e-3}, {"params": [log_a], "lr": 1e-2}])
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
t0 = time.perf_counter()
for i in range(4000):
    opt.zero_grad(); loss_fn(torch.rand(512, 4)).backward(); opt.step(); sch.step()
train_s = time.perf_counter() - t0

# Inference on the same nodes and time as the FEM answer
g = np.arange(1, 32) / 32
P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
Q = torch.tensor(np.c_[P, np.ones(len(P))], dtype=torch.float32)
runs = []
for _ in range(10):
    t0 = time.perf_counter()
    with torch.no_grad(): u_nn = model(Q).numpy().ravel()
    runs.append(time.perf_counter() - t0)

full = rng.random((5000, 4));
with torch.no_grad(): pred = model(torch.tensor(full, dtype=torch.float32)).numpy().ravel()
err = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
out = dict(alpha=float(torch.exp(log_a).item()), alpha_true=ALPHA, pinn_s=float(np.median(runs)), fem_s=fem_s,
           train_s=train_s, pinn_err=err(pred, exact(full)), fem_err=err(u_fem, u_true))
print(json.dumps(out))
