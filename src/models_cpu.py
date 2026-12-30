"""Symmetric eight-feature ridge anchors for CPU choice models."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

LOCAL = "M_local_dt"
GATE = "M_cog_3drawer_gate"
MLP = "M_mlp_instant"
TCN = "M_tcn_seq32"
MAX_EPOCHS = 12
PATIENCE = 3
BATCH_SIZE = 1024
RIDGE = .00035


def digest(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def state_digest(model):
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        h.update(name.encode())
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def tensors(data):
    x, z, s = (torch.from_numpy(np.ascontiguousarray(a, dtype="f4")) for a in data[:3])
    n = len(x)
    if (not n or x.shape != (n, 11, 8) or z.shape != (n, 6)
            or s.shape != (n, 32, 14) or not (s[:, -1, -1] == 1).all()):
        raise ValueError("Invalid dimensions or absent origin")
    return x, z, s


@torch.no_grad()
def experts(x):
    """Joint Newton iterations for four convex conditional logits: Local(6), Habit(7), Social(7), Full(8)."""
    x = x.double()
    n = len(x)
    allowed = torch.ones(4, 8, dtype=x.dtype)
    allowed[0, 6:] = 0.
    allowed[1, 7] = 0.
    allowed[2, 6] = 0.
    beta = torch.zeros_like(allowed)
    xf = x.view(-1, 8)
    obs = x[:, 0].mean(0)
    reg = RIDGE * torch.eye(8, dtype=x.dtype)
    for _ in range(28):
        logits = (xf @ beta.T).T.reshape(4, n, 11)
        p = logits.softmax(-1)
        mu = (p.transpose(0, 1) @ x).transpose(0, 1)
        grad = (mu.mean(1) - obs) * allowed + RIDGE * beta
        if grad.abs().max() < 1e-7:
            break
        second = (p.reshape(4, -1, 1) * xf).transpose(1, 2) @ xf
        h = (second - mu.transpose(1, 2) @ mu) / n
        h = h * allowed.unsqueeze(2) * allowed.unsqueeze(1) + reg
        step = torch.linalg.solve(h, grad.unsqueeze(-1)).squeeze(-1)

        def objective(b, v):
            return -v.log_softmax(-1)[:, :, 0].mean(1) + .5 * RIDGE * b.square().sum(1)

        prev = objective(beta, logits)
        for _ in range(24):
            trial = beta - step
            loss = objective(trial, (xf @ trial.T).T.reshape(4, n, 11))
            reject = loss > prev + 1e-13
            if not reject.any():
                break
            step[reject] *= .5
        else:
            raise ArithmeticError("Ridge line search failed")
        beta = trial
    else:
        raise ArithmeticError("Ridge fit did not converge")
    return beta.T.float().contiguous()


class CausalBlock(nn.Module):
    """Width-three 1D causal dilated convolution block with LayerNorm and residual update."""
    def __init__(self, width, dilation):
        super().__init__()
        self.d = dilation
        self.norm = nn.LayerNorm(width)
        self.kernel = nn.Linear(3 * width, width)
        self.out = nn.Linear(width, width)

    def forward(self, h, mask):
        d, n = self.d, h.shape[1]
        u = self.norm(h) * mask
        past = F.pad(u, (0, 0, 2 * d, 0))
        taps = torch.cat((past[:, :n], past[:, d:d + n], u), -1)
        return (h + self.out(F.gelu(self.kernel(taps)))) * mask


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(14, width)
        self.blocks = nn.ModuleList(CausalBlock(width, d) for d in (1, 2, 4))
        self.pool = nn.Linear(width, 1, bias=False)

    def forward(self, s):
        mask = s[:, :, -1:] > 0
        h = self.projection(s) * mask
        for block in self.blocks:
            h = block(h, mask)
        logits = self.pool(h).masked_fill(~mask, -torch.inf)
        pooled = (logits.softmax(1) * h).sum(1)
        return 0.5 * (pooled + h[:, -1])


class Gate(nn.Module):
    def __init__(self, beta):
        super().__init__()
        self.register_buffer("beta", beta[:, :3].clone())
        self.encoder = Encoder(12)
        self.gate = nn.Sequential(nn.Linear(18, 20), nn.GELU(), nn.Linear(20, 3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def weights(self, z, s):
        return self.gate(torch.cat((z, self.encoder(s)), 1)).log_softmax(1)

    def forward(self, x, z, s):
        logits = (x @ self.beta).log_softmax(1)
        return torch.logsumexp(logits + self.weights(z, s)[:, None], dim=2)


class CandidateHead(nn.Module):
    def __init__(self, context, width, inner, beta):
        super().__init__()
        # Symmetric full 8-feature (Local + Habit + Social) training-fold Newton ridge anchor
        self.register_buffer("anchor", beta[:, 3].clone())
        self.project = nn.Linear(8 + 6 + context, width)
        self.norm = nn.LayerNorm(width)
        self.residual = nn.Sequential(nn.Linear(width, inner), nn.GELU(), nn.Linear(inner, width))
        self.score = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, x, z, context=None):
        w = self.project.weight
        oz = z if context is None else torch.cat((z, context), 1)
        origin = F.linear(oz, w[:, 8:], self.project.bias)
        h = F.gelu(F.linear(x, w[:, :8]) + origin[:, None])
        h = h + self.residual(self.norm(h))
        delta = self.score(h).squeeze(-1)
        return (x @ self.anchor + delta).log_softmax(1)


class Choice(nn.Module):
    def __init__(self, sequence, beta):
        super().__init__()
        # Hula Valley design:
        # Both models share identical outer candidate-origin projection width=32.
        # MLP (instantaneous, context=0, inner=94) = 6,718 params vs TCN (Encoder(16) + context=16, inner=32) = 6,720 params (0.03% diff!).
        self.encoder = Encoder(16) if sequence else None
        self.head = CandidateHead(16, 32, 32, beta) if sequence else CandidateHead(0, 32, 94, beta)

    def forward(self, x, z, s):
        return self.head(x, z, self.encoder(s) if self.encoder else None)


@torch.no_grad()
def eval_nll(model, data):
    x, z, s = data
    total = 0.0
    n = len(x)
    for start in range(0, n, 2048):
        sl = slice(start, start + 2048)
        total += float(-model(x[sl], z[sl], s[sl])[:, 0].sum())
    return total / n


def train(name, seed, beta, data, validation=None, epochs=MAX_EPOCHS):
    torch.manual_seed(int(seed))
    model = Gate(beta) if name == GATE else Choice(name == TCN, beta)
    history = {}
    if validation is not None:
        history[0] = eval_nll(model.eval(), validation)
    if epochs == 0:
        return model.eval(), history

    lr = .010 if name == GATE else .007
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.003, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    x, z, s = data
    n = len(x)
    best_ep = 0
    best_val = history.get(0, float("inf"))

    for epoch in range(1, epochs + 1):
        model.train()
        g = torch.Generator().manual_seed(int(seed) * 131 + epoch * 1009)
        perm = torch.randperm(n, generator=g)
        for ix in perm.split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            loss = -model(x[ix], z[ix], s[ix])[:, 0].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        if validation is not None:
            val_nll = eval_nll(model.eval(), validation)
            history[epoch] = val_nll
            if val_nll < best_val - 1e-7:
                best_val = val_nll
                best_ep = epoch
            elif epoch - best_ep >= PATIENCE:
                break
    if validation is not None and not np.isfinite(list(history.values())).all():
        raise ArithmeticError("Invalid inner validation loss")
    return model.eval(), history


@torch.no_grad()
def predict(models, data, rotated, swapped, swapped2):
    x, z, s = data
    gate, mlp, tcn = (models[k] for k in (GATE, MLP, TCN))
    expert_lp = (x @ gate.beta).log_softmax(1)
    weights = gate.weights(z, s)
    context = tcn.encoder(s)
    lp = {
        LOCAL: expert_lp[:, :, 0],
        GATE: torch.logsumexp(expert_lp + weights[:, None], dim=2),
        MLP: mlp(x, z, s),
        TCN: tcn.head(x, z, context),
        TCN + "_rot": tcn.head(x, z, context[rotated]),
        TCN + "_clamp4": tcn(x, z, s[:, -4:]),
        TCN + "_past_swap_placebo": tcn(x, z, torch.cat((s[swapped, :-1], s[:, -1:]), 1)),
        TCN + "_past_swap_b": tcn(x, z, torch.cat((s[swapped2, :-1], s[:, -1:]), 1)),
        TCN + "_origin_only": tcn(x, z, s[:, -1:]),
    }
    return lp, weights.exp()


def run(inner, outer, seed, labels):
    """Select per-model epochs via inner animal split, refit on outer training animals, then score held-out labels."""
    if inner is not None:
        fit, val = map(tensors, inner)
        initial = experts(fit[0])
    full = tensors(outer[0])
    final = experts(full[0])
    models, selected, validation = {}, {}, {}
    for i, name in enumerate((GATE, MLP, TCN)):
        if inner is None:
            selected[name] = 6
        else:
            _, hist = train(name, seed + i, initial, fit, val)
            selected[name] = int(min(hist, key=hist.get))
            validation[name] = {str(k): v for k, v in hist.items()}
        models[name], _ = train(name, seed + i, final, full, epochs=selected[name])
    counts = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    counts[LOCAL] = 6
    if abs(counts[MLP] / counts[TCN] - 1) > .05:
        raise ValueError(f"Parameter mismatch: MLP={counts[MLP]} vs TCN={counts[TCN]}")
    test = tensors(outer[1])
    rot, swap, swap2 = (torch.from_numpy(np.ascontiguousarray(a, dtype="i8")) for a in outer[1][3:])
    lp, weights = predict(models, test, rot, swap, swap2)
    probs = {k: v.exp() for k, v in lp.items()}
    for p in probs.values():
        if not torch.isfinite(p).all() or (p.sum(1) - 1).abs().max() > 2e-5:
            raise ArithmeticError("Invalid choice distribution")
    audit = dict(seed=int(seed), parameter_counts=counts, selected_epochs=selected,
                 inner_validation_nll=validation, frozen_gate_coefficients=20,
                 epoch_rule="fixed_6" if inner is None else "inner_min_nll_0_to_12_patience3",
                 frozen_full8_anchor_coefficients={MLP: 8, TCN: 8},
                 state_sha256={LOCAL: digest(final[:6, 0]),
                               **{k: state_digest(m) for k, m in models.items()}},
                 probability_sha256={k: digest(v) for k, v in probs.items()},
                 gate_weights_sha256=digest(weights))
    y = torch.as_tensor(labels, dtype=torch.int64)
    if y.shape != (len(weights),) or y.min() < 0 or y.max() > 10:
        raise ValueError("Invalid held-out labels")
    return {k: -v.gather(1, y[:, None]).flatten().numpy() for k, v in lp.items()}, audit
