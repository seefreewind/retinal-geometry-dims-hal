"""Read-only cohort reanalysis: standardized OLS, HC3 and partial correlations."""
import numpy as np
from scipy import stats


def residualize(y, controls):
    controls = np.asarray(controls, dtype=float)
    if controls.ndim == 1: controls = controls[:, None]
    design = np.column_stack([np.ones(len(y)), controls])
    return np.asarray(y)-design@np.linalg.lstsq(design, y, rcond=None)[0]


def partial_correlation(y, x, controls, ranks=False):
    y, x, controls = np.asarray(y), np.asarray(x), np.asarray(controls)
    if controls.ndim == 1: controls = controls[:, None]
    if ranks:
        y, x = stats.rankdata(y), stats.rankdata(x)
        controls = np.column_stack([stats.rankdata(controls[:, j]) for j in range(controls.shape[1])])
    a, b = residualize(y, controls), residualize(x, controls)
    if min(a.std(), b.std()) < 1e-14: return np.nan, np.nan
    r = float(np.corrcoef(a, b)[0, 1])
    df = len(y)-controls.shape[1]-2
    t = r*np.sqrt(df/max(1-r*r, 1e-30))
    return r, float(2*stats.t.sf(abs(t), df))


def standardized_ols(y, predictors, predictor_names):
    y, x = np.asarray(y, dtype=float), np.asarray(predictors, dtype=float)
    n, k = x.shape
    if np.std(y, ddof=1) < 1e-14:
        return [], dict(n=n, status="constant_outcome", R2=np.nan)
    scales = x.std(axis=0, ddof=1)
    if np.any(scales < 1e-14): raise ValueError("Constant predictor")
    xs = (x-x.mean(axis=0))/scales
    ys = (y-y.mean())/y.std(ddof=1)
    design = np.column_stack([np.ones(n), xs])
    if np.linalg.matrix_rank(design) < k+1: raise ValueError("Rank-deficient regression")
    bread = np.linalg.inv(design.T@design)
    coefficient = bread@design.T@ys
    error = ys-design@coefficient
    leverage = np.sum((design@bread)*design, axis=1)
    meat = design.T@(design*(error/(1-leverage))[:, None]**2)
    covariance = bread@meat@bread
    se = np.sqrt(np.maximum(np.diag(covariance), 0.))
    df = n-k-1
    critical = stats.t.ppf(.975, df)
    vif = np.diag(np.linalg.inv(xs.T@xs/(n-1)))
    rows = []
    for j, name in enumerate(predictor_names):
        t = coefficient[j+1]/se[j+1] if se[j+1] > 0 else np.nan
        other = np.delete(x, j, axis=1)
        r, rp = partial_correlation(y, x[:, j], other)
        rs, rsp = partial_correlation(y, x[:, j], other, ranks=True)
        rows.append(dict(predictor=name, beta_standardized=float(coefficient[j+1]), HC3_se=float(se[j+1]),
                         beta_lo=float(coefficient[j+1]-critical*se[j+1]), beta_hi=float(coefficient[j+1]+critical*se[j+1]),
                         HC3_p=float(2*stats.t.sf(abs(t), df)), partial_r=r, partial_p=rp,
                         partial_spearman_r=rs, partial_spearman_p=rsp, VIF=float(vif[j])))
    return rows, dict(n=n, status="estimated", R2=float(1-np.sum(error**2)/np.sum(ys**2)),
                      condition_number=float(np.linalg.cond(design)), max_leverage=float(leverage.max()))


def rpr_group(values):
    return np.select([np.asarray(values) > .5, np.asarray(values) < -.5],
                     ["hyperopic", "myopic"], default="near_emmetropic")


def nonidentifiability_example():
    """Same saved summaries, different requested threshold masses."""
    a = np.array([-6., -5., -4.5, -3., -2.25, -2.25, -2.25, -2.25, -1., -1., 1., 2.])
    b = np.array([-6., -5., -4.5, -3., -3., -3., -1.5, -1.5, -1., -1., 1., 2.])
    return a, b
