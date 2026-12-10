import numpy as np
import pandas as pd

N_BOOT = 1000


def pair_errors(Yhat, Y):
    d = Yhat - Y
    return np.abs(d).mean(1), (d ** 2).mean(1)


def bootstrap(pids, per_pair, n_boot=N_BOOT, seed=0):
    uniq, inv = np.unique(pids, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    sums = {k: np.bincount(inv, weights=v, minlength=len(uniq)) for k, v in per_pair.items()}
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot).astype(float)
    den = W @ cnt
    boots = {k: (W @ s) / den for k, s in sums.items()}
    point = {k: v.mean() for k, v in per_pair.items()}
    return point, boots


def ci(b):
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def summary_table(Yhats, Y, pids, mask=None, ref='No-change', n_boot=N_BOOT):
    if mask is not None:
        Y, pids = Y[mask], pids[mask]
        Yhats = {k: v[mask] for k, v in Yhats.items()}
    mae, mse = {}, {}
    for k, v in Yhats.items():
        mae[k], mse[k] = pair_errors(v, Y)
    pm, bm = bootstrap(pids, mae, n_boot)
    ps, bs = bootstrap(pids, mse, n_boot)
    rows = []
    for k in Yhats:
        lo, hi = ci(bm[k]); rlo, rhi = ci(np.sqrt(bs[k]))
        dlo, dhi = ci(bm[k] - bm[ref])
        rows.append(dict(model=k, n_forecasts=len(Y), n_patients=len(np.unique(pids)),
                         MAE=pm[k], MAE_lo=lo, MAE_hi=hi,
                         RMSE=np.sqrt(ps[k]), RMSE_lo=rlo, RMSE_hi=rhi,
                         dMAE_vs_ref=pm[k] - pm[ref], dMAE_lo=dlo, dMAE_hi=dhi))
    return pd.DataFrame(rows), bm


def paired_differences(boot_mae, point_mae, pairs_to_compare):
    rows = []
    for a, b in pairs_to_compare:
        d = boot_mae[a] - boot_mae[b]
        lo, hi = ci(d)
        rows.append(dict(comparison=f'{a} - {b}', dMAE=point_mae[a] - point_mae[b], lo=lo, hi=hi,
                         significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def breakdown(Yhats, Y, pids, labels, order=None, n_boot=N_BOOT):
    frames = []
    for g in (order or sorted(np.unique(labels))):
        m = labels == g
        if m.sum() == 0:
            continue
        t, _ = summary_table(Yhats, Y, pids, m, n_boot=n_boot)
        t.insert(0, 'group', g)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def k_bin(k):
    return np.array([str(x) if x <= 5 else ('6-8' if x <= 8 else '9+') for x in k])


K_ORDER = ['1', '2', '3', '4', '5', '6-8', '9+']


def severity_bin(md):
    return np.where(md > -6, 'mild (MD > -6)', np.where(md >= -12, 'moderate (-12 to -6)', 'severe (MD < -12)'))


SEV_ORDER = ['mild (MD > -6)', 'moderate (-12 to -6)', 'severe (MD < -12)']


def horizon_bin(h):
    return np.where(h < 0.75, '< 9 months', np.where(h < 1.5, '9-18 months', '> 18 months'))


HOR_ORDER = ['< 9 months', '9-18 months', '> 18 months']


def retest_pairs(eyes, max_gap_days=90):
    D, M, P = [], [], []
    for e in eyes:
        gaps = np.diff(e['ages'])
        for i in np.where(gaps <= max_gap_days / 365.25)[0]:
            D.append(e['X'][i + 1] - e['X'][i]); M.append((e['X'][i + 1] + e['X'][i]) / 2); P.append(e['pid'])
    return np.array(D), np.array(M), np.array(P)


def noise_summary(eyes, name, n_boot=N_BOOT):
    D, M, P = retest_pairs(eyes)
    point, boots = bootstrap(P, {'retest': np.abs(D).mean(1)}, n_boot)
    lo, hi = ci(boots['retest'])
    s = np.sqrt(2)
    return dict(dataset=name, n_pairs=len(D), n_patients=len(np.unique(P)), retest_MAE=point['retest'],
                retest_lo=lo, retest_hi=hi, floor_MAE=point['retest'] / s, floor_lo=lo / s, floor_hi=hi / s), (D, M)


def retest_by_level(D, M, edges=(0, 5, 10, 15, 20, 25, 30, 40)):
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (M >= a) & (M < b)
        rows.append(dict(level=f'{a}-{b}', mean_abs_diff=np.abs(D[m]).mean() if m.any() else np.nan,
                         n=int(m.sum())))
    return pd.DataFrame(rows)


def region_masks(last, T=20):
    from data import neighbor_matrix
    NB = (neighbor_matrix() > 0) & ~np.eye(52, dtype=bool)
    d = last < T
    border = ((d.astype(int) @ NB.astype(int)) > 0) & ~d
    return {'all points': np.ones_like(d), 'damaged': d, 'border': border, 'at-risk': d | border,
            'healthy-far': ~(d | border)}


def group_mae(err, mk):
    n = mk.sum(1)
    keep = n > 0
    return (np.where(mk, err, 0).sum(1)[keep] / n[keep]), keep
