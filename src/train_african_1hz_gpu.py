"""Nested animal-held-out conditional choice, training and scoring."""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parent
SEED = 20261229
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for var in ("TEMP", "TMP", "TMPDIR", "TORCHINDUCTOR_CACHE_DIR"):
    os.environ[var] = str(ROOT)
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "4"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

LOCAL, FULL = "M_local_dt", "M_full8_linear"
GATE, MLP = "M_cog_3drawer_gate", "M_mlp_instant"
TCN, TRF = "M_tcn_seq32", "M_transformer_seq32"
SEQUENCE = (TCN, TRF)
STABLE = (MLP, *SEQUENCE)
TRAINED = (GATE, *STABLE)
RIDGE = .00035
SEEDS = (20261227, 20261228, SEED)
CADENCES = ("16S", "1MIN", "5MIN", "15MIN", "30MIN", "1H")
COMMON = {"MARA_HYENA": 5, "MPALA_BABOON": 17}
TARGETS = [src+"_"+dt for src in COMMON for dt in CADENCES] + [
    "KENYA_HYENA_5MIN", "GNP_KUDU_3MIN", "GNP_BUSHBUCK_3MIN"]
SMOKE = (TARGETS[0], TARGETS[6])
HORIZON = (*SMOKE, TARGETS[10], TARGETS[11])
KS = (1, 2, 4, 8, 16, 32)
PI = ["pi_local", "pi_habit", "pi_social"]
BASE = [LOCAL, FULL, *TRAINED, "equal_weight"]
ROT = ("_rot_full", "_rot_past31")
SCORES = BASE + [GATE+r for r in ROT] + [
    k+r for k in SEQUENCE for r in (*ROT, "_clamp4", "_origin_only", "_swap_a", "_swap_b")]


def require(test, msg):
    if not test:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False,
                       default=lambda x: x.tolist())+"\n").encode()


def save(p, value):
    tmp = p.with_name(p.name+".tmp")
    if p.suffix == ".parquet":
        value.to_parquet(tmp, index=False)
    elif p.suffix == ".csv":
        value.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    else:
        tmp.write_bytes(encode(value))
    if p.is_file() and file_sha(p) == file_sha(tmp):
        tmp.unlink()
    else:
        tmp.replace(p)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def engine(build):
    src = ROOT / "engine_gpu.cpp"
    win = os.name == "nt"
    lib = build / src.with_suffix(".dll" if win else ".so").name
    receipt = build / (lib.name+".json")
    key = file_sha(src)
    try:
        if lib.exists() and receipt.exists() and load_json(receipt) == dict(source=key, binary=file_sha(lib)):
            return load_lib(lib)
    except PermissionError:
        if not win:
            raise
        # Leave an inaccessible DLL and its receipt untouched.
        lib = build / f"engine_gpu_{time.time_ns()}.dll"
        receipt = build / (lib.name+".json")
    if win:
        vc = os.getenv("VCVARS64", "")
        prolog = f'call "{vc}" >nul && ' if Path(vc).is_file() else ""
        cmd = prolog + f'cl /nologo /EHsc /O2 /openmp /fp:precise /std:c++17 /LD "{src}" /Fe:{lib.name}'
    else:
        cmd = ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", "-std=c++17", str(src), "-o", lib.name]
    with tempfile.TemporaryDirectory(dir=build) as td:
        env = dict(os.environ, TEMP=td, TMP=td, TMPDIR=td, VSCMD_SKIP_SENDTELEMETRY="1")
        subprocess.run(cmd, check=True, cwd=td, shell=win, env=env)
        (Path(td)/lib.name).replace(lib)
    save(receipt, dict(source=key, binary=file_sha(lib)))
    return load_lib(lib)


def load_lib(lib):
    dll = ct.CDLL(str(lib.resolve()))
    P, I, D = ct.c_void_p, ct.c_int, ct.c_double
    dll.build.argtypes = [P,I,I,I,P,P,I,D,D,P,P,P,P]
    dll.build.restype = I
    return dll


def eligible(c):
    return np.flatnonzero(np.asarray(c["valid"]) >= 40)


def select_manifest(stage):
    packed = stage/"manifest_gpu.json"
    records = load_json(packed if packed.exists() else stage/"manifest.json")
    index = {c["cohort"]: dict(c, source_index=c.get("source_index", i)) for i,c in enumerate(records)}
    result = [index[name] for name in TARGETS]
    counts = [5]*6 + [26,25,25,24,22,17,6,11,8]
    for c,n in zip(result,counts):
        require(len(eligible(c)) == c["n_eligible"] == n and
                len(c["ids"]) == len(set(c["ids"])) == len(c["valid"]), c["cohort"])
    return result


def matched(records):
    common = {}
    for source,n in COMMON.items():
        sets = [{c["ids"][b] for b in eligible(c)} for c in records if c["source"] == source]
        common[source] = sorted(set.intersection(*sets))
        require(len(sets)==6 and len(common[source])==n, "Unexpected common animals")
    return common


def verified_file(stage,c):
    path = stage/(c["cohort"]+".npy")
    actual = file_sha(path)
    require(actual == c.get("sha256", actual), "Data digest mismatch: "+path.name)
    c["sha256"] = actual
    return path


def load_arrays(path,c):
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    require(a.flags.c_contiguous and a.dtype==np.float64 and a.shape==(c["fixes"],12),
            "Invalid staged shape or dtype")
    j = np.flatnonzero(a[:,7])
    b = a[j,10].astype(int)
    valid = [j[b==i] for i in range(len(c["ids"]))]
    require(list(map(len,valid))==c["valid"] and sum(c["valid"])==len(j), "Invalid staged counts")
    return a,valid


def eval_cap(c,smoke):
    return 128 if smoke else (8000 if c["n_eligible"]<15 else 2500)


def partitions(c):
    ids = eligible(c)
    return split(ids, 5 if len(ids)>=8 else len(ids), SEED)


def design(records):
    return {c["cohort"]: dict(folds=len(partitions(c)), animals=len(eligible(c)),
            held_out=sum(min(c["valid"][i],eval_cap(c,False)) for i in eligible(c))) for c in records}


def sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).view("u1"))
    return h.hexdigest()


def stride(j, n):
    return j if len(j) <= n else j[((np.arange(n) + .5) * len(j) / n).astype(int)]


def split(ids, number, seed):
    return [np.sort(v) for v in np.array_split(np.random.default_rng(seed).permutation(ids), number)]


def rotate(a, j, L):
    x, y = np.floor(a[j, 1:3].T / (2 * L)).astype(np.int64)
    b = a[j, 10].astype("i8")
    order = np.lexsort((a[j, 0], y, x, b))
    starts = np.r_[0, np.flatnonzero((np.diff(x[order]) != 0) | (np.diff(y[order]) != 0) | (np.diff(b[order]) != 0)) + 1]
    sizes = np.diff(np.r_[starts, len(order)])
    offset = np.repeat(starts, sizes)
    size = np.repeat(sizes, sizes)
    rot = order.copy()
    rot[order] = order[offset + (np.arange(len(j)) - offset + size // 2) % size]
    assert all(np.array_equal(v, v[rot]) for v in (x, y, b))
    return rot


def native(lib,a,dt,fit,idx,L,D):
    n = len(idx)
    require(a.flags.c_contiguous and a.dtype==np.float64 and a.shape[1]==12 and
            idx.flags.c_contiguous and fit.flags.c_contiguous and idx.dtype==fit.dtype==np.int32
            and 0<n<2**31 and len(a)<2**31, "Invalid native arguments")
    X = np.zeros((n, 11, 8), "f4")
    Z = np.zeros((n, 6), "f4")
    S = np.zeros((n, 32, 14), "f4")
    trace = np.empty((n, 10), "i4")
    ptr = lambda v: v.ctypes.data
    rc = lib.build(ptr(a), len(a), len(fit), dt, ptr(fit), ptr(idx), n, L, D, ptr(X), ptr(Z), ptr(S), ptr(trace))
    require(rc==0, f"engine error {rc}")
    return X,Z,S,trace


def build(lib, a, c, valid, train, test, cfg, inner=False):
    dt = c["dt"]
    N = len(valid)
    fit = np.zeros(N, "i4")
    fit[train] = 1
    require(len(train)>=2 and not fit[test].any(), "Animal leakage")
    jt = np.concatenate([valid[b] for b in train])
    median = float(np.median(a[jt + 1, 4]))
    D = max(10., median)
    L = max(50., min(500., round(2 * median)))
    def collect(bs,cap):
        return np.concatenate([stride(valid[b],cap) for b in bs])

    tr = collect(train,cfg.train_cap//len(train))
    limit = eval_cap(c,cfg.mode=="smoke")
    te = collect(test, min(limit,cfg.train_cap//len(test)) if inner else limit)
    idx = np.ascontiguousarray(np.r_[tr,te],"i4")
    X,Z,S,trace = native(lib,a,dt,fit,idx,L,D)
    donors = a[trace, 10].astype(int)
    require(fit[donors].all() and (donors != a[idx,10,None]).all() and a[trace,7].all()
            and (np.abs(a[trace+1,11]/dt-1)<=.1500001).all(), "Invalid donor")
    require((S[:,-4:,13]==1).all() and all(np.isfinite(t).all() for t in (X,Z,S)), "Bad features")
    lim = len(tr)
    names = lambda bs: [c["ids"][b] for b in bs]
    metadata = dict(
        train=names(train), eval=names(test), n_train=len(tr), n_eval=len(te), n_donor_steps=len(jt),
        D0=D, L_cell=L, L_rot=2 * L, median_train_step_m=median, donor_sha256=sha(trace), indices_sha256=sha(idx),
        feature_sha256=sha(X, Z, S),
    )
    return ((X[:lim], Z[:lim], S[:lim]), (X[lim:], Z[lim:], S[lim:])), metadata, te, jt


@torch.no_grad()
def experts(x):
    """Joint Newton iterations for four convex conditional logits: Local(6), Habit(7), Social(7), Full(8)."""
    # Keep float64 solves off low-throughput T4 FP64 hardware. Only the fitted
    # coefficients cross to CUDA. Inputs originate in host memory.
    x = torch.from_numpy(x).double()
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


class Residual(nn.Module):
    def __init__(self, width, inner):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,inner), nn.SiLU(),
                                 nn.Dropout(.1), nn.Linear(inner,width), nn.Dropout(.1))

    def forward(self, x):
        return x+self.net(x)


class CandidateHead(nn.Module):
    def __init__(self, context, width, inner, anchor):
        super().__init__()
        # Widen only the instantaneous feed-forward expansion to match the
        # midpoint of the two encoder models' total parameter counts.
        self.register_buffer("anchor",anchor.detach().clone())
        self.head = nn.Sequential(nn.Linear(14+context,width),
                                  *(Residual(width,inner) for _ in range(3)),
                                  nn.LayerNorm(width), nn.Linear(width,1,bias=False))
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, x, z, context=None):
        origin = z.float() if context is None else torch.cat((z.float(),context.float()),dim=-1)
        features = torch.cat((x.float(),origin[:,None].expand(-1,11,-1)),dim=-1)
        delta = self.head(features).squeeze(-1).float()
        with torch.amp.autocast(x.device.type,enabled=False):
            return ((x.float() @ self.anchor) + delta).log_softmax(1)


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.pad = 2*dilation
        self.dilation = dilation
        self.conv = nn.Conv1d(width,width,3,dilation=dilation)
        self.update = nn.Sequential(nn.SiLU(),nn.Dropout(.1),nn.Linear(width,width))

    def forward(self, x, mask):
        y = self.norm(x)*mask
        _,L,C = y.shape
        d = self.dilation
        xp = F.pad(y,(0,0,self.pad,0))
        cat_y = torch.cat((xp[:,:L],xp[:,d:d+L],y),dim=-1)
        w = self.conv.weight.permute(0,2,1).reshape(C,3*C)
        y = F.linear(cat_y,w,self.conv.bias)
        return (x+self.update(y))*mask


class TemporalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64,192)
        self.out = nn.Sequential(nn.Linear(64,64),nn.Dropout(.1))
        self.dropout = nn.Dropout(.1)
        self.ff = Residual(64,192)

    def forward(self, x, allowed, mask):
        b,l,_ = x.shape
        q,k,v = self.qkv(self.norm(x)).view(b,l,3,4,16).permute(2,0,3,1,4).unbind(0)
        with torch.amp.autocast(x.device.type,enabled=False):
            att = (q.float() @ k.float().transpose(-2,-1))*.25
            att = self.dropout(att.masked_fill(~allowed,-torch.inf).softmax(-1))
        h = (att.to(v.dtype) @ v).transpose(1,2).reshape(b,l,64)
        return self.ff(x+self.out(h))*mask


class Encoder(nn.Module):
    def __init__(self, width, transformer=False):
        super().__init__()
        self.transformer = transformer
        self.project = nn.Linear(14,width)
        if transformer:
            self.lag = nn.Sequential(nn.Linear(1,32),nn.SiLU(),nn.Linear(32,width))
            self.layers = nn.ModuleList(TemporalAttention() for _ in range(2))
            self.register_buffer("causal",torch.ones(32,32,dtype=torch.bool).tril())
            self.register_buffer("diag",torch.eye(32,dtype=torch.bool))
            self.combine = nn.Linear(2*width,width)
        else:
            self.layers = nn.ModuleList(CausalBlock(width,d) for d in (1,2,4))
        self.pool = nn.Linear(width,1)

    def tokens(self, s):
        valid = s[:,:,13]>0
        mask = valid.unsqueeze(-1)
        h = self.project(s)
        if self.transformer:
            h = (h+self.lag(s[:,:,12:13]))*mask
            # Each padded query can attend to itself only. Its output is erased.
            allowed = (self.causal & valid[:,None,None,:]) | self.diag
            for layer in self.layers:
                h = layer(h,allowed,mask)
        else:
            h = h*mask
            for layer in self.layers:
                h = layer(h,mask)
        return h,valid

    def forward(self, s):
        h,valid = self.tokens(s)
        logits = self.pool(h).squeeze(-1).float().masked_fill(~valid,-1e9)
        pooled = (logits.softmax(1).unsqueeze(-1)*h.float()).sum(1)
        if self.transformer:
            return self.combine(torch.cat((h[:,-1].float(),pooled),dim=-1).to(h.dtype)).float()
        return 0.5*(pooled+h[:,-1].float())


class SequenceChoice(nn.Module):
    def __init__(self, transformer, anchor):
        super().__init__()
        self.encoder = Encoder(64,transformer)
        self.head = CandidateHead(64,128,128,anchor)

    def forward(self, x, z, s):
        return self.head(x,z,self.encoder(s))


class Gate(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.register_buffer("experts",experts.detach().clone())
        self.encoder = Encoder(32)
        self.gate = nn.Sequential(nn.Linear(38,32),nn.SiLU(),nn.Linear(32,3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def log_pi(self,z,s):
        raw = self.gate(torch.cat((self.encoder(s),z.float()),dim=-1))
        with torch.amp.autocast(z.device.type,enabled=False):
            return raw.float().log_softmax(1)

    def forward(self,x,z,s):
        mix = self.log_pi(z,s)
        with torch.amp.autocast(x.device.type,enabled=False):
            expert = (x.float() @ self.experts.float()).log_softmax(1)
            return torch.logsumexp(expert+mix[:,None,:],dim=-1)



def model_for(name,beta):
    if name==GATE:
        return Gate(beta[:,:3])
    if name==MLP:
        return CandidateHead(0,128,232,beta[:,3])
    return SequenceChoice(name==TRF,beta[:,3])


def amp(cfg):
    if not cfg.amp:
        return nullcontext()
    return torch.amp.autocast("cuda",dtype=torch.bfloat16 if cfg.amp_dtype=="bfloat16" else torch.float16)


def predict(model,name,data,cfg):
    with amp(cfg):
        return model(*data[:2]) if name==MLP else model(*data)


def take(data,ix,name):
    return tuple(t[ix] for t in (data[:2] if name==MLP else data))


@torch.no_grad()
def validate(model,name,data,cfg):
    model.eval()
    values = []
    eval_bs = 4096 if cfg.mode=="full" else cfg.batch_size
    for j in range(0,len(data[0]),eval_bs):
        b = take(data,slice(j,j+eval_bs),name)
        values.append(-predict(model,name,b,cfg)[:,0])
    result = torch.cat(values).mean().item()
    require(math.isfinite(result), "Nonfinite calibration loss")
    return result


def train(name,seed,beta,data,cfg,cal=None,epochs=None):
    torch.manual_seed(seed)
    model = model_for(name,beta).to(cfg.device)
    curve = [] if cal is None else [validate(model,name,cal,cfg)]
    epochs = cfg.max_epochs if epochs is None else epochs
    if epochs==0:
        return model.eval(),curve
    opt = torch.optim.AdamW(model.parameters(),lr=.003 if name==GATE else .0015,
                            weight_decay=.001,**(dict(fused=True) if cfg.device=="cuda" else dict(foreach=False)))
    scaler = (torch.amp.GradScaler("cuda",init_scale=1024.0,enabled=True)
              if getattr(cfg,"use_scaler",False) else None)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    order = torch.Generator().manual_seed(seed)
    for epoch in range(1,epochs+1):
        model.train()
        perm = torch.randperm(len(data[0]),generator=order).to(cfg.device)
        pdata = take(data,perm,name)
        norms = []
        for j in range(0,len(perm),cfg.batch_size):
            batch = tuple(t[j:j+cfg.batch_size] for t in pdata)
            opt.zero_grad(set_to_none=True)
            loss = -predict(model,name,batch,cfg)[:,0].mean()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(),5.0,foreach=cfg.device=="cuda")
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                norms.append(grad_norm)
                opt.step()
        del batch,pdata
        if scaler is None:
            require(torch.isfinite(torch.stack(norms)).all().item(), "Nonfinite gradient")
        require(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item(),
                "Nonfinite model parameters")
        sched.step()
        if cal is not None:
            curve.append(validate(model,name,cal,cfg))
            if epoch-int(np.argmin(curve))>=3:
                break
    return model.eval(),curve


def state_sha(model):
    h = hashlib.sha256()
    for key,v in sorted(model.state_dict().items()):
        h.update(encode([key,str(v.dtype),list(v.shape)]))
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def seed_key(name,seed):
    return name if seed==SEED else f"{name}_seed{seed}"


def truncated(s,k):
    v = s.clone()
    v[:,:-k] = 0
    return v


def past_from(s,other):
    return torch.cat((other[:,:-1],s[:,-1:]),dim=1)


@torch.inference_mode()
def score_batch(models,beta,data,indices,sl,horizon,cfg):
    x,z,s = (v[sl] for v in data)
    rot,swap_a,swap_b = (data[2][idx[sl]] for idx in indices)
    gate = models[GATE]
    expert_lp = (x @ gate.experts).log_softmax(1)
    lp = {LOCAL:expert_lp[:,:,0], FULL:(x @ beta[:,3]).log_softmax(1)}
    with amp(cfg):
        log_pi = gate.log_pi(z,s)
    lp[GATE] = torch.logsumexp(expert_lp+log_pi[:,None,:],dim=-1)
    for key,model in models.items():
        name = key.split("_seed")[0]
        if name!=GATE:
            lp[key] = predict(model,name,(x,z,s),cfg)
    lp["equal_weight"] = torch.logsumexp(torch.stack([lp[k] for k in (LOCAL,GATE,MLP)]),0)-math.log(3)
    variants = dict(rot_full=rot,rot_past31=past_from(s,rot),clamp4=truncated(s,4),
                    origin_only=truncated(s,1),swap_a=past_from(s,swap_a),swap_b=past_from(s,swap_b))
    for suffix,seq in variants.items():
        names = (GATE,*SEQUENCE) if suffix.startswith("rot") else SEQUENCE
        for name in names:
            lp[name+"_"+suffix] = predict(models[name],name,(x,z,seq),cfg)
    if horizon:
        for name in SEQUENCE:
            reuse = {1:lp[name+"_origin_only"],4:lp[name+"_clamp4"],32:lp[name]}
            for k in KS:
                lp[f"{name}_k{k}"] = (reuse[k] if k in reuse else
                    predict(models[name],name,(x,z,truncated(s,k)),cfg))
    return lp,log_pi.exp()


def fit_fold(sets,stability,cfg,extra_from):
    (fit,cal,full,test), (inner_x,outer_x) = sets
    first,final = [experts(x).to(cfg.device) for x in (inner_x,outer_x)]
    history,models,extras = {},{},{}
    for seed in (SEEDS if stability else (SEED,)):
        for name in (TRAINED if seed==SEED else STABLE):
            key = seed_key(name,seed)
            # Preserve seed order for the probability digest on both passes.
            if seed!=SEED and extra_from is not None:
                models[key],history[key] = extra_from[key]
                continue
            _,curve = train(name,seed,first,fit,cfg,cal=cal)
            best = int(np.argmin(curve))
            model,_ = train(name,seed,final,full,cfg,epochs=best)
            models[key] = model
            history[key] = dict(seed=seed,inner_validation_nll=curve,selected_epoch=best,
                             state_sha256=state_sha(model),parameters=sum(p.numel() for p in model.parameters()))
            if seed!=SEED:
                extras[key] = model,history[key]
    return (first,final,models,history),extras


def fit_and_score_fold(sets,indices,labels,stability,horizon,cfg,extra_from=None,reuse_fit=None):
    test = sets[0][3]
    if reuse_fit is None:
        fitted,extras = fit_fold(sets,stability,cfg,extra_from)
    else:
        fitted,extras = reuse_fit,{}
    first,final,models,history = fitted
    midpoint = sum(history[k]["parameters"] for k in SEQUENCE)/2
    require(abs(history[MLP]["parameters"]/midpoint-1)<.02,"Parameter mismatch")
    chunks,weights = [],[]
    h = hashlib.sha256()
    require(labels.shape==(len(test[0]),) and np.isin(labels,np.arange(11)).all(),"Bad labels")
    eval_bs = 4096 if cfg.mode=="full" else cfg.batch_size
    for j in range(0,len(labels),eval_bs):
        sl = slice(j,j+eval_bs)
        lp,pi = score_batch(models,final,test,indices,sl,horizon,cfg)
        v = torch.stack(list(lp.values()),-1).cpu().numpy()
        p = np.exp(v)
        require(np.isfinite(v).all() and np.max(abs(p.sum(1)-1))<2e-5, "Invalid choice distribution")
        h.update(p.tobytes())
        chunks.append(-v[np.arange(len(v)),labels[sl]])
        weights.append(pi.cpu().numpy())
    pi = np.concatenate(weights)
    require(np.isfinite(pi).all() and (pi>=0).all() and np.max(abs(pi.sum(1)-1))<2e-5,"Invalid gate")
    audit = dict(history=history,probability_columns=list(lp),probability_sha256=h.hexdigest(),
                 gate_sha256=sha(pi),inner_experts=first.cpu().tolist(),outer_experts=final.cpu().tolist())
    return pd.DataFrame(np.concatenate(chunks),columns=list(lp)),pi,audit,extras,fitted


def run_fold(lib,a,c,valid,f,test,cfg):
    train_ids = np.setdiff1d(eligible(c),test)
    seed = SEED+c["source_index"]*100+f
    perm = np.random.default_rng(seed+77).permutation(train_ids)
    val,fit = np.split(perm,[max(1,round(.2*len(perm)))])
    (inner,cal),im,_,_ = build(lib,a,c,valid,fit,val,cfg,True)
    (outer,held),om,j,jt = build(lib,a,c,valid,train_ids,test,cfg)
    q40, q60 = np.quantile(a[jt, 9], [.4, .6])
    temp = a[jt, 3]
    temp = temp[np.isfinite(temp) & (temp >= -5.) & (temp <= 60.)]
    q25, q75 = np.quantile(temp, [.25, .75]) if len(temp) >= 40 else (None, None)
    rot = rotate(a, j, om["L_cell"])
    perm = np.random.default_rng(seed + 17).permutation(len(j))
    swap = perm.copy()
    swap[perm] = np.roll(perm, 1)
    perm2 = np.random.default_rng(seed + 29).permutation(len(j))
    swap2 = perm2.copy()
    swap2[perm2] = np.roll(perm2, 1)
    require((swap != np.arange(len(j))).all() and (swap2 != np.arange(len(j))).all()
            and not np.array_equal(swap,swap2), "Bad derangements")
    state = np.where(
        (a[j, 8] < .45) | (a[j, 9] < q40),
        "exante_encamped_satiated",
        np.where((a[j, 8] >= .7) & (a[j, 9] > q60), "exante_active_transit", "exante_intermediate"),
    )
    base = dict(inner=im, outer=om, q40=q40, q60=q60, q25=q25, q75=q75, rot_swap_sha256=sha(rot, swap, swap2))
    scrambled = np.random.default_rng(seed + 93).integers(0, 11, len(j))
    name = c["cohort"]
    tensors = [tuple(torch.as_tensor(x,device=cfg.device) for x in data) for data in (inner,cal,outer,held)]
    sets = tensors,(inner[0],outer[0])
    idx = [torch.as_tensor(x,dtype=torch.long,device=cfg.device) for x in (rot,swap,swap2)]
    stability = name in SMOKE and f==0
    refit_scrambled = cfg.scramble_refit_folds=="all" or f==0
    scores,pi,d1,extras,fitted = fit_and_score_fold(sets,idx,np.zeros(len(j),"i8"),stability,name in HORIZON,cfg)
    if refit_scrambled:
        fitted = None  # Release primary models before the independent refit.
    alt,_,d2,_,_ = fit_and_score_fold(sets,idx,scrambled,stability,name in HORIZON,cfg,
                                     extra_from=extras if stability else None,reuse_fit=fitted)
    require(d1==d2,"Label-flip decision drift")
    changed = (scores!=alt).any(axis=1).sum()
    require(changed>0 and np.any(scrambled!=0),"Ineffective scrambled control")
    test_id = a[j, 10].astype(int)
    valid_t = np.isfinite(a[j, 3]) & (a[j, 3] >= -5.) & (a[j, 3] <= 60.)
    rows = pd.DataFrame(dict(
        cohort=name, animal_id=np.array(c["ids"])[test_id], origin_index=j, fold=f, state=state,
        past_speed=a[j, 9], R4_past=a[j, 8], temperature_valid=valid_t,
        hot=(valid_t & (a[j, 3] >= q75)) if q75 is not None else False,
        cool=(valid_t & (a[j, 3] <= q25)) if q25 is not None else False,
        history_steps=held[2][:, :, 13].sum(1).astype(int), rotated=rot != np.arange(len(j)),
        swapped_index=j[swap], swapped2_index=j[swap2], rotated_index=j[rot],
        scrambled=scrambled, **dict(zip(PI,pi.T))))
    rows = pd.concat([rows,scores,alt.add_prefix("scrambled_")],axis=1)
    require(np.isfinite(rows.select_dtypes("number").to_numpy()).all(),"Invalid fold output")
    audit = dict(decisions_normal=dict(**base,**d1),decisions_scrambled=dict(**base,**d2),
                 scrambled_full_refit=refit_scrambled,
                 changed_score_rows=int(changed),changed_labels=int((scrambled!=0).sum()))
    return rows,audit


def contrasts(animals):
    pairs = [(FULL,LOCAL),(GATE,LOCAL),(MLP,FULL),(TRF,TCN)]
    for k in (GATE,*SEQUENCE):
        pairs += [(k,k+r) for r in ROT]
    for k in SEQUENCE:
        pairs += [(k,ref) for ref in (MLP,FULL,LOCAL,GATE,"equal_weight",k+"_origin_only",
                  k+"_clamp4",k+"_swap_a",k+"_swap_b")]
        pairs += [(k+"_swap_a",k+"_swap_b")]
    delta = np.column_stack([animals[a]-animals[b] for a,b in pairs])
    n = len(animals)
    ix = np.random.default_rng(SEED).integers(n,size=(10000,n))
    counts = np.zeros((len(ix),n),dtype="i4")
    np.add.at(counts,(np.arange(len(ix))[:,None],ix),1)
    lo,hi = np.quantile(counts @ delta/n,[.025,.975],axis=0)
    return dict(n_animals=n,animal_ids=list(animals.index),single_animal=n==1,
                contrasts=[dict(left=a,right=b,mean=mean,lo95=l,hi95=h)
                 for (a,b),mean,l,h in zip(pairs,delta.mean(0),lo,hi)])


def by_animal(df,cols):
    return df[cols].astype("f8").groupby(df.animal_id,sort=True).mean()


def aggregate(records,common,out,cfg,config,decisions,refits):
    cohort,curve,states,horizons,animals = [],[],[],[],[]
    boot,stability,thermal = {},{},[]
    cols = SCORES+PI+["rotated","history_steps","hot","cool","temperature_valid"]
    for c in records:
        name = c["cohort"]
        keys = [k for k in decisions[0] if k.startswith(name+"__fold")]
        if not keys:
            continue
        df = pd.concat([pd.read_parquet(out/"folds"/(k+".parquet")) for k in keys],ignore_index=True)
        expected = {i for k in keys for i in decisions[0][k]["outer"]["eval"]}
        require(set(df.animal_id)==expected and df.origin_index.is_unique and
                df.cohort.eq(name).all() and np.isfinite(df[cols].to_numpy(dtype=float)).all(),
                "Incomplete or invalid evaluation")
        if cfg.mode=="full":
            require(expected=={c["ids"][i] for i in eligible(c)} and
                    len(df)==design([c])[name]["held_out"],"Coverage mismatch")
        info = dict(cohort=name,source=c["source"],dt_seconds=c["dt"])
        units = by_animal(df,cols)
        units.insert(0,"n_choices",df.groupby("animal_id").size())
        animals.append(units.reset_index().assign(**info))

        def summarize(u):
            return dict(**info,n_animals=len(u),n_choices=int(u.n_choices.sum()),
                        **u[cols].mean().to_dict())

        cohort.append(summarize(units))
        boot[name] = {"all_eligible":contrasts(units)}
        if c["source"] in common:
            ids = common[c["source"]]
            sub = units.loc[units.index.isin(ids)]
            if cfg.mode=="full":
                require(set(sub.index)==set(ids),"Missing matched animals")
            for label,u in (("all_eligible",units),("common",sub)):
                if len(u):
                    curve.append(dict(**summarize(u),population=label,animal_ids="|".join(u.index),
                                      complete=cfg.mode=="full"))
                    if label=="common":
                        boot[name][label] = contrasts(u)
        calibrated = sum(decisions[0][k]["q25"] is not None for k in keys)
        status = ("no_valid_collar_temperature" if not df.temperature_valid.any() else
                  "insufficient_training_data" if not calibrated else "available")
        thermal.append(dict(**info,status=status,calibrated_folds=calibrated,
                            valid_temperatures=int(df.temperature_valid.sum()),
                            hot_choices=int(df.hot.sum()),cool_choices=int(df.cool.sum())))
        groups = list(df.groupby("state",sort=True))+[(s,df.loc[df[s]]) for s in ("hot","cool")]
        for label,g in groups:
            if len(g):
                u = by_animal(g,cols)
                u["n_choices"] = g.groupby("animal_id").size()
                states.append(dict(**summarize(u),subset=label,thermal_status=status))
        if name in HORIZON:
            for model in SEQUENCE:
                for k in KS:
                    col = f"{model}_k{k}"
                    means = by_animal(df,[col])[col]
                    require(np.isfinite(means).all(),"Invalid horizon")
                    horizons.append(dict(**info,model=model,K=k,n_animals=len(means),n_choices=len(df),
                                    mean_nll=means.mean(),nll_minus_k32=(means-units[model]).mean()))
        if name in SMOKE:
            stability[name] = {}
            for model in STABLE:
                s = by_animal(df.loc[df.fold==0],[seed_key(model,i) for i in SEEDS])
                s.columns = list(map(str,SEEDS))
                stability[name][model] = dict(animal_nll=s.to_dict("index"),mean_nll=s.mean().to_dict(),
                                              sample_sd=s.mean().std(ddof=1))
    for suffix,rows in (("cohort_summary",cohort),("cadence_curve",curve),
                        ("state_thermal_summary",states),("horizon_k_curve",horizons),
                        ("thermal_coverage",thermal),("animal_summary",pd.concat(animals,ignore_index=True))):
        frame = pd.DataFrame(rows)
        require(not frame.isna().any().any() and np.isfinite(frame.select_dtypes("number")).all().all(),
                "Invalid summary: "+suffix)
        save(out/f"african_gpu_{suffix}.csv",frame)
    save(out/"african_gpu_bootstrap_contrasts.json",dict(draws=10000,seed=SEED,unit="animal",
         statistic="paired mean NLL(left) minus NLL(right), percentile 95%",cohorts=boot))
    save(out/"fold0_seed_stability.json",stability)
    for label,d in zip(("normal","scrambled"),decisions):
        save(out/("decisions_"+label+".json"),d)
    summary = dict(config=config,metric="NLL (nats/choice), mean within animal then across animals",
                   folds=len(decisions[0]),held_out_choices=sum(t["n_choices"] for t in cohort),
                   scrambled_refit_folds=sum(refits),drifted_folds=0,nonfinite_scores=0,cohorts=cohort,common_ids=common,
                   full_design=design(records),thermal_coverage=thermal,smoke_only=cfg.mode=="smoke",
                   parameter_counts={k:v["parameters"] for k,v in next(iter(decisions[0].values()))["history"].items()
                                     if k in TRAINED})
    save(out/"african_gpu_summary.json",summary)
    return summary


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["smoke","full"],default="smoke")
    p.add_argument("--scramble-refit-folds",choices=["all","fold0"],
                   help="Independent scrambled refits (default: all in smoke, fold0 in full)")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--allow-fp32-cuda",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--stage-dir",type=Path,required=True)
    p.add_argument("--out-dir",type=Path)
    p.add_argument("--resume",action="store_true")
    cfg = p.parse_args(argv)
    if cfg.scramble_refit_folds is None:
        cfg.scramble_refit_folds = "all" if cfg.mode=="smoke" else "fold0"
    cfg.amp,cfg.amp_dtype,cfg.use_scaler = False,"float32",False
    cfg.compute_capability,cfg.device_name = None,"CPU"
    if cfg.device=="cuda":
        require(torch.cuda.is_available(),"CUDA unavailable")
        major,minor = torch.cuda.get_device_capability()
        cfg.compute_capability = f"{major}.{minor}"
        cfg.device_name = torch.cuda.get_device_name()
        if major>=8:
            cfg.amp,cfg.amp_dtype,cfg.use_scaler = True,"bfloat16",False
        elif major==7 and cfg.allow_fp32_cuda:
            cfg.amp,cfg.amp_dtype,cfg.use_scaler = True,"float16",True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg.train_cap,cfg.batch_size,cfg.max_epochs = (512,256,2) if cfg.mode=="smoke" else (36000,2048,12)
    cfg.out_dir = (cfg.out_dir or ROOT/("results_"+cfg.mode)).resolve()

    return cfg


def restore(meta,path,config,key):
    if not (meta.exists() and path.exists()):
        return None
    try:
        d = load_json(meta)
    except (ValueError,OSError):
        return None
    require(d.get("config")==config and d.get("key")==key, "Incompatible checkpoint. Use a fresh output directory.")
    if (d.get("parquet_sha256")!=file_sha(path) or d.get("decisions_normal")!=d.get("decisions_scrambled")
            or d.get("audit_sha256")!=digest(encode([d.get("decisions_normal"),d.get("decisions_scrambled")]))):
        return None
    return d


def main(argv=None):
    start = time.perf_counter()
    cfg = options(argv)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    stage,out = cfg.stage_dir.resolve(),cfg.out_dir
    records = select_manifest(stage)
    common = matched(records)
    folds = out/"folds"
    folds.mkdir(parents=True,exist_ok=True)
    config = {k:v for k,v in vars(cfg).items() if k not in ("out_dir","resume","stage_dir")}
    config.update(seed=SEED,driver=file_sha(__file__),native=file_sha(ROOT/"engine_gpu.cpp"),
                  torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,
                  manifest=digest(encode(records)),ridge=RIDGE,patience=3)
    decisions = [{},{}]
    refits = []
    lib = None
    print(cfg.mode,cfg.device_name,cfg.amp_dtype,flush=True)
    for c in records:
        name = c["cohort"]
        if cfg.mode=="smoke" and name not in SMOKE:
            continue
        path = verified_file(stage,c)
        fold_cfg = dict(config,data=c["sha256"])
        arrays = None
        for f,test in enumerate(partitions(c)):
            if cfg.mode=="smoke" and f:
                break
            key = f"{name}__fold{f}"
            meta,parquet = folds/(key+".json"),folds/(key+".parquet")
            if meta.exists() and not cfg.resume:
                raise FileExistsError("Use --resume or a fresh --out-dir for "+key)
            saved = restore(meta,parquet,fold_cfg,key) if cfg.resume else None
            if saved is None:
                if lib is None:
                    lib = engine(out)
                if arrays is None:
                    arrays = load_arrays(path,c)
                df,saved = run_fold(lib,arrays[0],c,arrays[1],f,test,cfg)
                save(parquet,df)
                saved.update(config=fold_cfg,key=key,parquet_sha256=file_sha(parquet),
                             audit_sha256=digest(encode([saved["decisions_normal"],saved["decisions_scrambled"]])))
                save(meta,saved)
                action = "saved"
            else:
                action = "restored"
            require(saved.get("scrambled_full_refit") is (cfg.scramble_refit_folds=="all" or f==0)
                    and saved["changed_score_rows"]>0 and saved["changed_labels"]>0,"Invalid scrambled audit")
            refits.append(saved["scrambled_full_refit"])
            for d,label in zip(decisions,("normal","scrambled")):
                d[key] = saved["decisions_"+label]
            print(f"{time.perf_counter()-start:.2f}s {action} {key}",flush=True)
    require(decisions[0]==decisions[1],"Label leakage")
    expected = 2 if cfg.mode=="smoke" else sum(x["folds"] for x in design(records).values())
    require(len(decisions[0])==expected,"Missing fold")
    result = aggregate(records,common,out,cfg,config,decisions,refits)
    print(f'{result["folds"]} folds, {result["held_out_choices"]} choices, 0 drift, {time.perf_counter()-start:.2f}s')
    return result


if __name__=="__main__":
    main()
