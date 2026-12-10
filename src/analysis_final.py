import json
import sys

import numpy as np
import pandas as pd

import evaluate as ev

MODELS = ['No-change', 'LR', 'NN smoothed LR', 'CNN', 'LSTM', 'GRU']
FILES = {'No-change': 'No-change', 'LR': 'LR', 'NN smoothed LR': 'NN_smoothed_LR', 'CNN': 'CNN', 'LSTM': 'LSTM',
         'GRU': 'GRU', 'GRU (MAE loss)': 'GRU_MAE', 'CNN (last 3 tests)': 'CNN_3'}
SPAN_ORDER = ['<1', '1-2', '2-4', '4-6', '6+']
DATASETS = (('UWHVF CV', 'cv'), ('Indiana', 'indiana'))


def load_preds(res, key, names=MODELS):
    return {m: np.load(f'{res}/pred_{FILES[m]}.npz')[key] for m in names}


def span_bin(s):
    return np.array(pd.cut(s, [-1e-9, 1, 2, 4, 6, 100], labels=SPAN_ORDER, right=False).astype(str))


def main(out, uw_csv, iu_vf, iu_master):
    from data import load_indiana, load_uwhvf
    from pairs import build_pairs
    res = f'{out}/results/final'
    uw, _ = load_uwhvf(uw_csv)
    iu, _ = load_indiana(iu_vf, iu_master)
    out_t = {k: [] for k in ('summary', 'vs_gru', 'by_k', 'by_span', 'by_progression', 'by_severity', 'by_region',
                             'sensitivity')}
    for (tag, key), eyes in zip(DATASETS, (uw, iu)):
        P = build_pairs(eyes)
        p = load_preds(res, key)
        Y, pid = P['Y'], P['pid']

        def add(name, t):
            t.insert(0, 'dataset', tag); out_t[name].append(t)

        t, boots = ev.summary_table(p, Y, pid)
        add('summary', t)
        d = ev.paired_differences(boots, dict(zip(t.model, t.MAE)), [(m, 'GRU') for m in MODELS if m != 'GRU'])
        add('vs_gru', d)
        add('by_k', ev.breakdown(p, Y, pid, ev.k_bin(P['k']), ev.K_ORDER))
        span = np.array([eyes[e]['ages'][k - 1] - eyes[e]['ages'][0] for e, k in zip(P['eye'], P['k'])])
        add('by_span', ev.breakdown(p, Y, pid, span_bin(span), SPAN_ORDER))
        add('by_progression', ev.breakdown(p, Y, pid, P['prog'], ['stable', 'worsening']))
        add('by_severity', ev.breakdown(p, Y, pid, ev.severity_bin(P['md_last']), ev.SEV_ORDER))
        last = np.stack([eyes[e]['X'][k - 1] for e, k in zip(P['eye'], P['k'])])
        mk = ev.region_masks(last, 20)
        for g in ('at-risk', 'healthy-far'):
            per, keep = {}, None
            for m in MODELS:
                per[m], keep = ev.group_mae(np.abs(p[m] - Y), mk[g])
            pt, bt = ev.bootstrap(pid[keep], per)
            rows = []
            for m in MODELS:
                dd = bt[m] - bt['No-change']
                rows.append(dict(group=g, model=m, n_forecasts=int(keep.sum()), points_per_forecast=mk[g].sum(1).mean(),
                                 MAE=pt[m], MAE_lo=ev.ci(bt[m])[0], MAE_hi=ev.ci(bt[m])[1],
                                 dMAE_vs_ref=pt[m] - pt['No-change'], dMAE_lo=ev.ci(dd)[0], dMAE_hi=ev.ci(dd)[1]))
            add('by_region', pd.DataFrame(rows))
        if tag == 'Indiana':
            g = P['group']
            diag = np.where(g == 'PWG', 'glaucoma', np.where(g == 'SUS', 'suspect', np.where(g == 'CTR', 'control', 'other')))
            ev.breakdown(p, Y, pid, diag, ['glaucoma', 'suspect', 'control']).to_csv(f'{res}/indiana_by_diagnosis.csv', index=False)
        for a, b in (('GRU (MAE loss)', 'GRU'), ('CNN (last 3 tests)', 'CNN')):
            q = load_preds(res, key, [a, b])
            t, boots = ev.summary_table(q, Y, pid, ref=b)
            t.insert(0, 'comparison', f'{a} vs {b}')
            add('sensitivity', t)
    pd.DataFrame([dataset_summary(uw, 'UWHVF'), dataset_summary(iu, 'Indiana')]).to_csv(f'{res}/dataset_summary.csv', index=False)
    pd.DataFrame([ev.noise_summary(uw, 'UWHVF')[0], ev.noise_summary(iu, 'Indiana')[0]]).to_csv(f'{res}/noise.csv', index=False)
    region_noise(uw, iu).to_csv(f'{res}/region_noise.csv', index=False)
    for k, v in out_t.items():
        pd.concat(v, ignore_index=True).to_csv(f'{res}/{k}.csv', index=False)
    grid = []
    for n in ('GRU', 'LSTM', 'CNN'):
        grid += json.load(open(f'{res}/tuning_{n}.json'))
    pd.DataFrame(grid).to_csv(f'{res}/tuning.csv', index=False)
    print(pd.read_csv(f'{res}/summary.csv')[['dataset', 'model', 'MAE', 'MAE_lo', 'MAE_hi', 'RMSE']].round(3).to_string())


def dataset_summary(eyes, name):
    from data import eye_slope
    n = np.array([len(e['ages']) for e in eyes])
    fu = np.array([e['ages'][-1] - e['ages'][0] for e in eyes])
    gaps = np.concatenate([np.diff(e['ages']) for e in eyes])
    slopes = np.array([eye_slope(e) for e in eyes]); ok = ~np.isnan(slopes)
    return dict(dataset=name, patients=len({e['pid'] for e in eyes}), eyes=len(eyes), tests=int(n.sum()),
                forecast_pairs=int((n - 1).sum()), eyes_ge3_tests=int((n >= 3).sum()),
                tests_per_eye_median=float(np.median(n)), tests_per_eye_max=int(n.max()),
                followup_yrs_median=float(np.median(fu)), followup_yrs_mean=float(fu.mean()),
                gap_yrs_median=float(np.median(gaps)), age_first_test_median=float(np.median([e['ages'][0] for e in eyes])),
                md_first_test_median=float(np.nanmedian([e['md'][0] for e in eyes])),
                eyes_with_slope=int(ok.sum()), eyes_worsening=int((slopes[ok] <= -0.5).sum()),
                slope_median=float(np.median(slopes[ok])))


def region_noise(uw, iu, T=20):
    rows = []
    for tag, eyes in (('UWHVF CV', uw), ('Indiana', iu)):
        D, F, Pp = [], [], []
        for e in eyes:
            for i in np.where(np.diff(e['ages']) <= 90 / 365.25)[0]:
                D.append(e['X'][i + 1] - e['X'][i]); F.append(e['X'][i]); Pp.append(e['pid'])
        D, F, Pp = np.array(D), np.array(F), np.array(Pp)
        mk = ev.region_masks(F, T)
        for g in ('all points', 'at-risk', 'damaged', 'border', 'healthy-far'):
            v, keep = ev.group_mae(np.abs(D), mk[g])
            pt, bt = ev.bootstrap(Pp[keep], {'r': v})
            lo, hi = ev.ci(bt['r'])
            rows.append(dict(dataset=tag, threshold_dB=T, group=g, n_retest_pairs=int(keep.sum()), retest_MAE=pt['r'],
                             floor_MAE=pt['r'] / np.sqrt(2), floor_lo=lo / np.sqrt(2), floor_hi=hi / np.sqrt(2)))
    return pd.DataFrame(rows)


def region_by_k(out, uw_csv, iu_vf, iu_master):
    from data import load_indiana, load_uwhvf
    from pairs import build_pairs
    res = f'{out}/results/final'
    rows = []
    for (tag, key), eyes in zip(DATASETS, (load_uwhvf(uw_csv)[0], load_indiana(iu_vf, iu_master)[0])):
        P = build_pairs(eyes); p = load_preds(res, key); kb = ev.k_bin(P['k'])
        last = np.stack([eyes[e]['X'][k - 1] for e, k in zip(P['eye'], P['k'])])
        mk = ev.region_masks(last, 20)
        for g in ('at-risk', 'healthy-far'):
            for m in MODELS:
                v, keep = ev.group_mae(np.abs(p[m] - P['Y']), mk[g])
                for b in ev.K_ORDER:
                    sel = kb[keep] == b
                    rows.append(dict(dataset=tag, group=g, k=b, model=m, n_forecasts=int(sel.sum()),
                                     MAE=v[sel].mean() if sel.any() else np.nan))
    pd.DataFrame(rows).to_csv(f'{res}/by_region_and_k.csv', index=False)


def eye_table(out, uw_csv, iu_vf, iu_master):
    from data import load_indiana, load_uwhvf
    rows = []
    for name, eyes in (('UWHVF', load_uwhvf(uw_csv)[0]), ('Indiana', load_indiana(iu_vf, iu_master)[0])):
        rows += [dict(dataset=name, tests=len(e['ages']), followup_yrs=round(float(e['ages'][-1] - e['ages'][0]), 3))
                 for e in eyes]
    pd.DataFrame(rows).to_csv(f'{out}/results/final/eyes.csv', index=False)


INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
COL = {'No-change': '#257de0', 'LR': '#f47230', 'NN smoothed LR': '#00b894', 'CNN': '#f2a600', 'LSTM': '#ee7fac',
       'GRU': '#6a4ce2'}


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                         'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
                         'font.family': 'DejaVu Sans'})
    return plt


def _grouped(ax, t, order, labels=None, models=MODELS):
    w, x = 0.8 / len(models), np.arange(len(order))
    for i, m in enumerate(models):
        r = t[t.model == m].set_index('group').reindex(order)
        xi = x + (i - (len(models) - 1) / 2) * w
        ax.bar(xi, r.MAE, width=w * 0.92, color=COL[m], label=m)
        ax.errorbar(xi, r.MAE, yerr=[r.MAE - r.MAE_lo, r.MAE_hi - r.MAE], fmt='none', ecolor=INK, capsize=2, lw=1)
    n = t[t.model == models[0]].set_index('group').reindex(order).n_forecasts
    ax.set_xticks(x, [f'{labels[g] if labels else g}\n(n={int(v):,})' for g, v in zip(order, n)])
    ax.set_ylabel('MAE (dB)'); ax.grid(axis='x', visible=False)


def figures(out):
    plt = _style()
    import os
    res, fd = f'{out}/results/final', f'{out}/figures'
    os.makedirs(fd, exist_ok=True)
    s = pd.read_csv(f'{res}/summary.csv')
    noise = pd.read_csv(f'{res}/noise.csv').set_index('dataset')
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    fig.subplots_adjust(wspace=0.45)
    for a, (ds, nk) in zip(ax, (('UWHVF CV', 'UWHVF'), ('Indiana', 'Indiana'))):
        t = s[s.dataset == ds].set_index('model').loc[MODELS]
        y = np.arange(len(MODELS))[::-1]
        for yi, m in zip(y, MODELS):
            r = t.loc[m]
            a.barh(yi, r.MAE, height=0.62, color=COL[m])
            a.errorbar(r.MAE, yi, xerr=[[r.MAE - r.MAE_lo], [r.MAE_hi - r.MAE]], color=INK, capsize=3, lw=1.2)
            a.text(r.MAE_hi + 0.05, yi, f'{r.MAE:.2f}', va='center', color=INK, fontsize=10)
        a.set_yticks(y, MODELS); a.grid(axis='y', visible=False)
        a.axvline(noise.loc[nk, 'floor_MAE'], ls='--', color=INK2, lw=1.5)
        a.set_xlabel('MAE (dB), 95% CI'); a.set_title(ds, loc='left')
        a.set_xlim(0, s.MAE_hi.max() * 1.18)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], ls='--', color=INK2)], ['Noise floor'], loc='lower center', bbox_to_anchor=(0.5, -0.07))
    fig.savefig(f'{fd}/fig2_main_result.png', facecolor='white'); plt.close(fig)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.subplots_adjust(hspace=0.5, wspace=0.25)
    for col, (ds, _) in enumerate(DATASETS):
        for row, (f, order, xl) in enumerate((('by_k', ev.K_ORDER, 'Number of past tests'),
                                              ('by_span', SPAN_ORDER, 'Years covered by past tests'))):
            t = pd.read_csv(f'{res}/{f}.csv', dtype={'group': str}); t = t[t.dataset == ds]
            a = ax[row, col]; x = np.arange(len(order))
            for m in MODELS:
                r = t[t.model == m].set_index('group').reindex(order)
                a.plot(x, r.MAE, '-o', color=COL[m], lw=2, ms=5, mec='white', label=m)
            a.set_xticks(x, order); a.set(xlabel=xl, ylabel='MAE (dB)'); a.set_title(ds, loc='left')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(f'{fd}/fig3_by_tests_and_years.png', facecolor='white'); plt.close(fig)
    import os
    plt.rcParams.update({'font.size': 14})
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    t = pd.read_csv(f'{res}/by_k.csv', dtype={'group': str}); x = np.arange(len(ev.K_ORDER))
    for a, (ds, title) in zip(ax, (('UWHVF CV', 'UW 5-fold CV'), ('Indiana', 'Indiana external test'))):
        for m in MODELS:
            r = t[(t.dataset == ds) & (t.model == m)].set_index('group').reindex(ev.K_ORDER)
            a.plot(x, r.MAE, '-o', color=COL[m], lw=2.4, ms=7, mec='white', mew=1.5, label=m)
        a.set_xticks(x, ev.K_ORDER); a.set(xlabel='Number of past tests used (k)', ylabel='MAE (dB)')
        a.set_title(title, fontsize=16)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.08), fontsize=13)
    slide = os.environ.get('SLIDE_DIR')
    fig.savefig(f'{fd}/fig3b_mae_by_past_tests_6models.png', facecolor='white')
    if slide:
        for ext in ('png', 'svg'):
            fig.savefig(f'{slide}/fig4_mae_by_past_tests_6models.{ext}', facecolor='white')
    plt.close(fig)
    plt.rcParams.update({'font.size': 11})
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    fig.subplots_adjust(hspace=0.55, wspace=0.2)
    sev_lab = {o: o.split(' ')[0].capitalize() + '\n' + o[o.index('('):] for o in ev.SEV_ORDER}
    for col, (ds, _) in enumerate(DATASETS):
        t = pd.read_csv(f'{res}/by_progression.csv'); _grouped(ax[0, col], t[t.dataset == ds], ['stable', 'worsening'],
                                                               {'stable': 'Stable', 'worsening': 'Worsening'})
        ax[0, col].set_title(ds, loc='left')
        t = pd.read_csv(f'{res}/by_severity.csv'); _grouped(ax[1, col], t[t.dataset == ds], ev.SEV_ORDER, sev_lab)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(f'{fd}/fig4_progression_and_damage.png', facecolor='white'); plt.close(fig)
    t = pd.read_csv(f'{res}/by_region_and_k.csv', dtype={'k': str})
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    fig.subplots_adjust(hspace=0.3, wspace=0.25)
    x = np.arange(len(ev.K_ORDER))
    for r, (g, gl) in enumerate((('at-risk', 'At-risk points'), ('healthy-far', 'Healthy points far from damage'))):
        for c, (ds, _) in enumerate(DATASETS):
            a = ax[r, c]
            for m in MODELS:
                q = t[(t.dataset == ds) & (t.group == g) & (t.model == m)].set_index('k').reindex(ev.K_ORDER)
                a.plot(x, q.MAE, '-o', color=COL[m], lw=2, ms=5, mec='white', label=m)
            a.set_title(f'{ds}: {gl}', loc='left', fontsize=11); a.set_ylabel('MAE (dB)')
            if r == 1:
                a.set_xticks(x, ev.K_ORDER); a.set_xlabel('Number of past tests')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.03))
    fig.savefig(f'{fd}/fig5_regions_by_past_tests.png', facecolor='white'); plt.close(fig)
    rn = pd.read_csv(f'{res}/region_noise.csv').set_index(['dataset', 'group'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, (ds, _) in zip(ax, DATASETS):
        t = pd.read_csv(f'{res}/by_region.csv'); t = t[t.dataset == ds]
        _grouped(a, t, ['at-risk', 'healthy-far'], {'at-risk': 'At-risk points', 'healthy-far': 'Healthy points far from damage'})
        for i, g in enumerate(('at-risk', 'healthy-far')):
            a.hlines(rn.loc[(ds, g), 'floor_MAE'], i - 0.42, i + 0.42, colors=INK2, linestyles='--', lw=1.5)
        a.set_title(ds, loc='left')
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h + [plt.Line2D([], [], ls='--', color=INK2)], l + ['Noise floor'], loc='lower center', ncol=7,
               bbox_to_anchor=(0.5, -0.1))
    fig.savefig(f'{fd}/fig5b_regions_overall.png', facecolor='white'); plt.close(fig)
    g = pd.read_csv(f'{res}/tuning.csv')
    sens = pd.read_csv(f'{res}/sensitivity.csv')
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    fig.subplots_adjust(wspace=0.35)
    lab, val, col = [], [], []
    for _, r in g.iterrows():
        if r.model in ('GRU', 'LSTM'):
            lab.append(f"{r.model} {int(r.rnn_hidden)}, {'change' if r.residual else 'direct'}")
        else:
            lab.append(f"CNN k{int(r.kernel_size)} pools {int(r.n_pools)}{', std' if r.standardize else ''}")
        val.append(r.val_MAE); col.append(COL[r.model])
    y = np.arange(len(lab))[::-1]
    ax[0].barh(y, np.minimum(val, 4.0), color=col)
    for yi, v in zip(y, val):
        ax[0].text(min(v, 4.0) + 0.02, yi, f'{v:.2f}', va='center', fontsize=8)
    ax[0].set_yticks(y, lab, fontsize=8); ax[0].set_xlim(2.5, 4.3); ax[0].set_xlabel('Validation MAE (dB)')
    ax[0].set_title('Tuning grid (fold-0 validation)', loc='left'); ax[0].grid(axis='y', visible=False)
    for a, comp, names, title in ((ax[1], 'GRU (MAE loss) vs GRU', ['GRU', 'GRU (MAE loss)'], 'GRU loss'),
                                  (ax[2], 'CNN (last 3 tests) vs CNN', ['CNN', 'CNN (last 3 tests)'], 'CNN input tests')):
        t = sens[sens.comparison == comp]
        x = np.arange(2)
        for i, (nm, lb) in enumerate(zip(names, ['MSE loss', 'MAE loss'] if 'GRU' in comp else ['last test', 'last 3 tests'])):
            r = t[t.model == nm].set_index('dataset').loc[['UWHVF CV', 'Indiana']]
            a.bar(x + (i - 0.5) * 0.38, r.MAE, width=0.36, yerr=[r.MAE - r.MAE_lo, r.MAE_hi - r.MAE], capsize=3,
                  color=['#6a4ce2', '#b7a6f2'][i] if 'GRU' in comp else ['#f2a600', '#f8d27a'][i], label=lb)
        a.set_xticks(x, ['UW CV', 'Indiana']); a.set_ylabel('MAE (dB)'); a.set_title(title, loc='left')
        a.set_ylim(0, None); a.legend(fontsize=9); a.grid(axis='x', visible=False)
    fig.savefig(f'{fd}/fig7_sensitivity.png', facecolor='white'); plt.close(fig)
    t = pd.read_csv(f'{res}/indiana_by_diagnosis.csv')
    fig, ax = plt.subplots(figsize=(9, 4))
    _grouped(ax, t, ['glaucoma', 'suspect', 'control'], {'glaucoma': 'Glaucoma', 'suspect': 'Suspect', 'control': 'Normal'})
    ax.legend(ncol=6, loc='upper center', bbox_to_anchor=(0.5, -0.2), fontsize=9)
    fig.savefig(f'{fd}/fig6_indiana_by_diagnosis.png', facecolor='white'); plt.close(fig)


if __name__ == '__main__':
    if sys.argv[2] == '--figures-only':
        figures(sys.argv[1])
    else:
        main(*sys.argv[1:5]); region_by_k(*sys.argv[1:5]); eye_table(*sys.argv[1:5]); figures(sys.argv[1])
