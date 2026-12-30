"""Nested choice experiment across all 32 eligible African mammal guild strata (parallelized cleanly by cohort)."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from prepare import P, CACHE, lib, dump, np, pd, time, json
import models_cpu as models

SEED = 20261229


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


def build(a, c, valid, train, test, inner):
    dt = c["dt"]
    N = len(valid)
    fit = np.zeros(N, "i4")
    fit[train] = 1
    assert len(train) >= 2 and not fit[test].any()
    jt = np.concatenate([valid[b] for b in train])
    median = float(np.median(a[jt + 1, 4]))
    D = max(10., median)
    L = max(50., min(500., round(2 * median)))
    cap = 1200 if c["n_eligible"] < 20 else 350

    def collect(bs, limit):
        return np.concatenate([stride(stride(valid[b], cap), limit) for b in bs])

    tr = collect(train, 4000 // len(train))
    te = collect(test, max(1, 1200 // len(test)) if inner else cap)
    idx = np.ascontiguousarray(np.r_[tr, te], "i4")
    n = len(idx)
    X = np.zeros((n, 11, 8), "f4")
    Z = np.zeros((n, 6), "f4")
    S = np.zeros((n, 32, 14), "f4")
    trace = np.empty((n, 10), "i4")
    ptr = lambda v: v.ctypes.data
    rc = lib.build(ptr(a), len(a), N, dt, ptr(fit), ptr(idx), n, L, D, ptr(X), ptr(Z), ptr(S), ptr(trace))
    assert rc == 0, rc
    donors = a[trace, 10].astype(int)
    assert fit[donors].all() and (donors != a[idx, 10, None]).all() and a[trace, 7].all()
    assert (S[:, -4:, 13] == 1).all() and np.isfinite(X).all() and np.isfinite(S).all()
    lim = len(tr)
    names = lambda bs: [c["ids"][b] for b in bs]
    metadata = dict(
        train=names(train), eval=names(test), n_train=len(tr), n_eval=len(te), n_donor_steps=len(jt),
        D0=D, L_cell=L, L_rot=2 * L, median_train_step_m=median, donor_sha256=sha(trace), indices_sha256=sha(idx),
        feature_sha256=sha(X, Z, S),
    )
    return ((X[:lim], Z[:lim], S[:lim]), (X[lim:], Z[lim:], S[lim:])), metadata, te, jt


def fold(a, c, valid, train, test, f, seed):
    aux = c["status"] == "auxiliary"
    if aux:
        inner = im = None
    else:
        perm = np.random.default_rng(seed + 77).permutation(train)
        val, fit = np.split(perm, [max(1, round(.2 * len(perm)))])
        inner, im, _, _ = build(a, c, valid, fit, val, True)
    (tr, te), om, j, jt = build(a, c, valid, train, test, False)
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
    assert (swap != np.arange(len(j))).all() and (swap2 != np.arange(len(j))).all()
    outer = tr, te + (rot, swap, swap2)
    state = np.where(
        (a[j, 8] < .45) | (a[j, 9] < q40),
        "exante_encamped_satiated",
        np.where((a[j, 8] >= .7) & (a[j, 9] > q60), "exante_active_transit", "exante_intermediate"),
    )
    base = dict(inner=im, outer=om, q40=q40, q60=q60, q25=q25, q75=q75, rot_swap_sha256=sha(rot, swap, swap2))
    scrambled = np.random.default_rng(seed + 93).integers(0, 11, len(j))
    scores, d1 = models.run(inner, outer, seed, np.zeros(len(j), dtype="i8"))
    alt, d2 = models.run(inner, outer, seed, scrambled)
    assert set(scrambled) == set(range(11)) and any(not np.array_equal(alt[k], scores[k]) for k in scores)
    test_id = a[j, 10].astype(int)
    valid_t = np.isfinite(a[j, 3]) & (a[j, 3] >= -5.) & (a[j, 3] <= 60.)
    rows = pd.DataFrame(dict(
        animal_id=np.array(c["ids"])[test_id], origin_index=j, fold=f, state=state,
        past_speed=a[j, 9], R4_past=a[j, 8], T_collar=np.where(valid_t, a[j, 3], np.nan),
        hot=(valid_t & (a[j, 3] >= q75)) if q75 is not None else False,
        cool=(valid_t & (a[j, 3] <= q25)) if q25 is not None else False,
        history_steps=te[2][:, :, 13].sum(1).astype(int), rotated=rot != np.arange(len(j)),
        swapped_index=j[swap], swapped2_index=j[swap2], rotated_index=j[rot],
        scrambled=scrambled, scrambled_nll=alt[models.TCN], **scores,
    ))
    return rows, dict(**base, **d1), dict(**base, **d2)


def run_cohort(args):
    ci, c, resume = args
    out = P / "folds"
    name = c["cohort"]
    start = time.perf_counter()
    a = np.load(CACHE / (name + ".npy"), mmap_mode="r")
    assert a.flags.c_contiguous and a.shape[1] == 12
    allj = np.flatnonzero(a[:, 7])
    b = a[allj, 10].astype(int)
    valid = [allj[b == i] for i in range(len(c["ids"]))]
    ids = np.flatnonzero(np.array(c["valid"]) >= 40)
    loc_norm, loc_scram = {}, {}
    for f, test in enumerate(split(ids, len(ids) if len(ids) < 8 else 5, SEED)):
        key = name + "__" + str(f)
        meta = out / (key + ".json")
        target = out / (key + ".parquet")
        if resume and meta.exists() and target.exists():
            loc_norm[key], loc_scram[key] = json.loads(meta.read_text(encoding="utf8"))
            continue
        train = np.setdiff1d(ids, test)
        rows, d1, d2 = fold(a, c, valid, train, test, f, SEED + ci * 100 + f)
        loc_norm[key] = d1
        loc_scram[key] = d2
        rows.to_parquet(target, index=False)
        dump("folds/" + key + ".json", [d1, d2])
        if d1 != d2:
            raise RuntimeError(f"DRIFT {key}")
    elapsed = round(time.perf_counter() - start, 2)
    return ci, name, len(ids), elapsed, loc_norm, loc_scram


def evaluate(resume=False):
    out = P / "folds"
    out.mkdir(exist_ok=True)
    if not resume and any(out.iterdir()):raise FileExistsError('Choose an empty output or --resume')
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf8"))
    t0 = time.perf_counter()
    tasks = [(ci, c, resume) for ci, c in enumerate(manifest) if c["status"] != "ineligible"]
    workers = min(6, max(1, (os.cpu_count() or 8) // 2))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_cohort, t): t[1]["cohort"] for t in tasks}
        for fut in as_completed(futs):
            ci, name, n_ids, dt_s, ln, ls = fut.result()
            results.append((ci, ln, ls))
            print(f"{time.perf_counter() - t0:6.2f}s | {name:26s} | N={n_ids:2d} | {dt_s:5.2f}s", flush=True)
    results.sort(key=lambda x: x[0])
    normal, scrambled = {}, {}
    for _, ln, ls in results:
        normal.update(ln)
        scrambled.update(ls)
    dump("decisions_normal.json", normal)
    dump("decisions_scrambled.json", scrambled)
    dump("stage/eval_seconds.json", time.perf_counter() - t0)


if __name__ == "__main__":
    import sys
    evaluate("--resume" in sys.argv)
