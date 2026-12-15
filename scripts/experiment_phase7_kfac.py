"""Phase 7 gate experiment: K-FAC (Kronecker-factored Gauss-Newton) for the phi-network Monge-Ampere loss at a single tau.

The MLP is run in Taylor mode: every hidden tensor carries (value, d_a value, d_a d_bbar value) as
1 + 6 + 18 = 25 real "copies" that share each Linear layer's weight. K-FAC-expand factors are built
from layer inputs a (all copies, bias only on the value copy) and MC-sampled GGN output gradients.
Step: Martens-Grosse K-FAC with exact-quadratic-model rescaling + momentum (2D subspace) and
Levenberg-Marquardt damping adaptation.

Results are summarised in docs/phase7_accuracy_gate_report.md (section 6).

usage: CALABIO_EXP_DIR=<dir with ref_k3.pkl> python scripts/experiment_phase7_kfac.py MODE HIDDEN DEPTH SECONDS [BATCH] [SAMPLES]
MODE: adam | kfac | check
"""
import os, sys, time, math, warnings
import numpy as np, torch
from torch.func import functional_call, jvp

warnings.filterwarnings("ignore")
from calabio.geometry import symmetric_tetraquadric, make_points
from calabio.metrics import (NeuralMetricDataset, PhiNetworkMetric, neural_diagnostics, slope_zero_family,
                             InterpolatedAlgebraicReference)
from calabio.metrics.trainer import _ma_loss_and_barrier

MODE, H, D, SECS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
BATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 16384
NS = int(sys.argv[6]) if len(sys.argv) > 6 else 100000
SP = os.environ.get("CALABIO_EXP_DIR", ".")  # holds ref_k3.pkl (benchmark --reference-cache) and the jet cache
dev = "cuda"
torch.manual_seed(0)
cy = symmetric_tetraquadric(3)
fam = slope_zero_family(cy)
p1 = np.array([1.0])
t = fam.kahler(p1)


# ---------------------------------------------------------------- data + feature jets (cached)
def feature_jets(features, Z, J, chunk=4096):
    vs, ds, Ds = [], [], []
    for a in range(0, Z.shape[0], chunk):
        Zc, Jc = Z[a:a + chunk], J[a:a + chunk]
        n = Zc.shape[0]
        u = torch.zeros((n, 6), dtype=torch.float64, device=Z.device, requires_grad=True)
        zeta = torch.complex(u[:, :3], u[:, 3:])
        x = features(Zc + torch.einsum("nma,na->nm", Jc, zeta))
        F = x.shape[1]
        G = torch.zeros(n, 6, F, dtype=torch.float64, device=Z.device)
        Hs = torch.zeros(n, 6, 6, F, dtype=torch.float64, device=Z.device)
        for k in range(F):
            g = torch.autograd.grad(x[:, k].sum(), u, create_graph=True)[0]
            G[:, :, k] = g.detach()
            for j in range(6):
                Hs[:, :, j, k] = torch.autograd.grad(g[:, j].sum(), u, retain_graph=True)[0]
        d = 0.5 * torch.complex(G[:, :3], -G[:, 3:])
        Dd = 0.25 * torch.complex(Hs[:, :3, :3] + Hs[:, 3:, 3:], Hs[:, :3, 3:] - Hs[:, 3:, :3])
        vs.append(x.detach()); ds.append(d); Ds.append(Dd)
    return pack(torch.cat(vs), torch.cat(ds), torch.cat(Ds))


def pack(v, d, Dd):
    n, h = v.shape
    return torch.cat([v[:, None], d.real, d.imag, Dd.real.reshape(n, 9, h), Dd.imag.reshape(n, 9, h)], 1)


def unpack(T):
    n, _, h = T.shape
    return (T[:, 0], torch.complex(T[:, 1:4], T[:, 4:7]),
            torch.complex(T[:, 7:16], T[:, 16:25]).reshape(n, 3, 3, h))


def sq(T):
    v, d, Dd = unpack(T)
    return pack(v * v, 2 * v[:, None] * d, 2 * v[:, None, None] * Dd + 2 * d[:, :, None] * d.conj()[:, None, :])


cache = os.path.join(SP, f"kfac_data_{NS}.pt")
m = PhiNetworkMetric(cy, hidden=H, depth=D, activation="square", device=dev)
if os.path.exists(cache):
    C = torch.load(cache, weights_only=False)
else:
    ref = InterpolatedAlgebraicReference.load(os.path.join(SP, "ref_k3.pkl"), fam)
    C = {}
    for name, n_, seed in (("tr", NS, 0), ("te", 5000, 1)):
        pts = make_points(cy, "tetraquadric", n_, np.random.default_rng(seed))
        ds_ = NeuralMetricDataset(cy, pts, t, device=dev)
        g_ref = torch.cat([ref.g(ds_.Z[a:a + 4096], ds_.J[a:a + 4096], p1, t) for a in range(0, ds_.n, 4096)])
        C[name] = dict(pts=pts, g_ref=g_ref.cpu(), T0=feature_jets(m.features, ds_.Z, ds_.J).float().cpu())
    torch.save(C, cache)


def dataset(name):
    ds_ = NeuralMetricDataset(cy, C[name]["pts"], t, device=dev)
    ds_.g_ref = C[name]["g_ref"].to(dev)
    return ds_, C[name]["T0"].to(dev)


dtr, T0tr = dataset("tr")
dte, T0te = dataset("te")
BIAS = torch.zeros(25, 1, device=dev); BIAS[0] = 1.0
m.to(torch.float32)
layers = [m.mlp.in_proj] + list(m.mlp.layers) + [m.mlp.out_proj]


def forward(params, T, capture=None):
    """Taylor-mode MLP -> d dbar phi (n,3,3). params: dict name->tensor (functional)."""
    def lin(i, X):
        W, b = params[f"w{i}"], params[f"b{i}"]
        out = X @ W.T + BIAS * b
        if capture is not None:
            capture.append((X, out))
        return out
    h = sq(lin(0, T))
    for i in range(1, len(layers) - 1):
        h = h + sq(lin(i, h))
    out = lin(len(layers) - 1, h)
    return unpack(out)[2][..., 0]


def get_params():
    p = {}
    for i, L in enumerate(layers):
        p[f"w{i}"], p[f"b{i}"] = L.weight, L.bias
    return p


def batch_loss(params, idx, capture=None):
    g = dtr.g_ref[idx] + forward(params, T0tr[idx], capture).to(torch.complex128)
    return _ma_loss_and_barrier(g, dtr.dpb2[idx], dtr.w[idx])


def sigma_test():
    return neural_diagnostics(m, dte, cy)["sigma"]


if MODE == "check":
    m.to(torch.float64)
    p = {k: v.double() for k, v in get_params().items()}
    with torch.no_grad():
        for L in layers:
            L.weight.normal_(0, 0.3)
    p = {k: v.detach().double() for k, v in get_params().items()}
    idx = torch.arange(2000, device=dev)
    ddp = forward(p, T0tr[idx].double())
    from calabio.metrics.neural import local_wirtinger_hessian
    ref_ = local_wirtinger_hessian(m.phi, dtr.Z[idx], dtr.J[idx], create_graph=False)
    print("taylor vs autograd rel err", float((ddp - ref_).abs().max() / ref_.abs().max()), "(fp32 jets)")
    sys.exit()

params = get_params()
names = list(params)
nparam = sum(v.numel() for v in params.values())
print(f"mode {MODE} hidden {H} depth {D} params {nparam} batch {BATCH} n_train {dtr.n}", flush=True)
print(f"[0] sigma_test {sigma_test():.4f}", flush=True)
gen = torch.Generator(device=dev); gen.manual_seed(0)
t0 = time.time()
log_every = 30.0
next_log = log_every
step = 0
hist = []


def log(extra=""):
    global next_log
    s = sigma_test()
    hist.append((time.time() - t0, step, s))
    print(f"[{step}] t={time.time() - t0:.0f}s sigma_test {s:.4f} {extra}", flush=True)
    next_log += log_every


if MODE == "adam":
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    total_est = None
    while time.time() - t0 < SECS:
        perm = torch.randperm(dtr.n, generator=gen, device=dev)
        for a in range(0, dtr.n, BATCH):
            idx = perm[a:a + BATCH]
            frac = min((time.time() - t0) / SECS, 1.0)
            for gp in opt.param_groups:  # cosine to 5% over the time budget
                gp["lr"] = 3e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            opt.zero_grad()
            loss, _ = batch_loss(params, idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            step += 1
            if time.time() - t0 > next_log:
                log(f"loss {float(loss):.3e}")
            if time.time() - t0 > SECS:
                break

else:  # ---------------------------------------------------------------- K-FAC
    EMA, INV_EVERY, PI = 0.95, 5, True
    KF = os.environ.get("KF", "expand")
    lam = float(os.environ.get("LAM0", "1e-2"))
    gam = float(os.environ.get("GAM0", "1e-2"))
    OMEGA = math.sqrt(10.0)
    A = [None] * len(layers); B = [None] * len(layers)
    Ainv = [None] * len(layers); Binv = [None] * len(layers)
    prev = None  # previous update (dict)

    def unflat_layers(grads):
        return [torch.cat([grads[f"w{i}"], grads[f"b{i}"][:, None]], 1) for i in range(len(layers))]

    def to_dict(mats):
        out = {}
        for i, M in enumerate(mats):
            out[f"w{i}"], out[f"b{i}"] = M[:, :-1], M[:, -1]
        return out

    def dot(x, y):
        return sum((x[k] * y[k]).sum() for k in names)

    def residual_fn(p, idx, eta_mean):
        g = dtr.g_ref[idx] + forward(p, T0tr[idx]).to(torch.complex128)
        from calabio.core.linalg3 import det3x3_hermitian
        eta = det3x3_hermitian(g) * dtr.dpb2[idx]
        w = dtr.w[idx]
        return torch.sqrt(w / w.sum()) * (eta / eta_mean - 1.0)

    while time.time() - t0 < SECS:
        idx = torch.randint(0, dtr.n, (BATCH,), generator=gen, device=dev)
        # gradient + capture (one pass)
        cap = []
        p_live = {k: v.detach().requires_grad_(True) for k, v in params.items()}
        g = dtr.g_ref[idx] + forward(p_live, T0tr[idx], cap).to(torch.complex128)
        loss, eta = _ma_loss_and_barrier(g, dtr.dpb2[idx], dtr.w[idx])
        w = dtr.w[idx]
        eta_mean = ((w * eta).sum() / w.sum()).detach()
        r = torch.sqrt(w / w.sum()) * (eta / eta_mean - 1.0)
        eps = torch.randn(r.shape, generator=gen, device=dev, dtype=r.dtype)
        outs = [o for _, o in cap]
        gr = torch.autograd.grad(loss, list(p_live.values()), retain_graph=True)
        go = torch.autograd.grad((eps * r).sum(), outs)
        grad = {k: v.detach() for k, v in zip(names, gr)}
        n_ = BATCH * 25
        for i, ((X, _), G_) in enumerate(zip(cap, go)):
            a = torch.cat([X.detach(), BIAS.expand(X.shape[0], 25, 1)], -1)
            if KF == "reduce":
                a, gg, nn_ = a.mean(1), G_.sum(1), BATCH
            else:
                a, gg, nn_ = a.reshape(n_, -1), G_.reshape(n_, -1), n_
            An = a.T @ a / nn_
            Bn = gg.T @ gg
            A[i] = An if A[i] is None else EMA * A[i] + (1 - EMA) * An
            B[i] = Bn if B[i] is None else EMA * B[i] + (1 - EMA) * Bn
        del cap, go, outs
        pdet = {k: v.detach() for k, v in params.items()}
        f = lambda p: residual_fn(p, idx, eta_mean)
        gm = unflat_layers(grad)

        def inverses(gm_):
            Ai, Bi = [], []
            for i in range(len(layers)):
                da, db = A[i].shape[0], B[i].shape[0]
                ma_, mb_ = float(torch.trace(A[i])) / da, max(float(torch.trace(B[i])) / db, 1e-30)
                Ai.append(torch.linalg.inv(A[i] + math.sqrt(gm_) * ma_ * torch.eye(da, device=dev)))
                Bi.append(torch.linalg.inv(B[i] + math.sqrt(gm_) * mb_ * torch.eye(db, device=dev)))
            return Ai, Bi

        def propose(Ai, Bi):
            delta = to_dict([-0.5 * Bi[i] @ gm[i] @ Ai[i] for i in range(len(layers))])
            dirs = [delta] + ([prev] if prev is not None else [])
            Jv = [jvp(f, (pdet,), (d_,))[1] for d_ in dirs]
            k_ = len(dirs)
            Mu = torch.zeros(k_, k_, dtype=torch.float64, device=dev)
            Dm = torch.zeros(k_, k_, dtype=torch.float64, device=dev)
            b = torch.zeros(k_, dtype=torch.float64, device=dev)
            for i in range(k_):
                b[i] = dot(grad, dirs[i]).double()
                for j in range(k_):
                    Mu[i, j] = (Jv[i] * Jv[j]).sum()
                    Dm[i, j] = dot(dirs[i], dirs[j]).double()
            coef = -0.5 * torch.linalg.solve(Mu + lam * Dm, b)
            upd = {k: sum(float(coef[i]) * dirs[i][k] for i in range(k_)) for k in names}
            return upd, float(coef @ b + coef @ Mu @ coef), coef

        if step % INV_EVERY == 0:
            best = None
            for gc in ((gam / OMEGA, gam, gam * OMEGA) if step > 0 else (gam,)):
                Ai, Bi = inverses(gc)
                upd, pred, coef = propose(Ai, Bi)
                if best is None or pred < best[0]:
                    best = (pred, gc, Ai, Bi, upd, coef)
            pred, gam, Ainv, Binv, upd, coef = best
            gam = min(max(gam, 1e-10), 1e2)
        else:
            upd, pred, coef = propose(Ainv, Binv)
        with torch.no_grad():
            for k in names:
                params[k].add_(upd[k])
            new_loss, _ = batch_loss(params, idx)
        rho = (float(new_loss) - float(loss)) / pred if pred < 0 else -1.0
        if rho < 0:  # reject
            with torch.no_grad():
                for k in names:
                    params[k].sub_(upd[k])
            lam *= 3.0
            prev = None
        else:
            prev = upd
            if rho > 0.75:
                lam *= 0.9
            elif rho < 0.25:
                lam *= 1.5
        lam = min(max(lam, 1e-8), 1e3)
        step += 1
        if time.time() - t0 > next_log:
            log(f"loss {float(loss):.3e} rho {rho:.2f} lam {lam:.2e} gam {gam:.1e} coef {[round(float(c), 3) for c in coef]}")

log("final")
print("RESULT", MODE + ("-" + os.environ.get("KF", "expand") if MODE == "kfac" else ""), H, D, BATCH, NS, "sigma", hist[-1][2], "time", round(hist[-1][0]), "steps", step)
print("HIST", [(round(a), b, round(c, 5)) for a, b, c in hist])
