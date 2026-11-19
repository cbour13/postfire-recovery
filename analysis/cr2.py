"""CR2 cluster-robust standard errors with Bell-McCaffrey degrees of freedom.

Hand-coded for stage 2 (36 fires in 33 clusters), because statsmodels has no
CR2 correction. It follows Pustejovsky and Tipton (2018), the method in R's
clubSandwich, and is checked against clubSandwich in tests/test_day4b_cr2.py
and in analysis/stage2.py.

Weighted least squares: beta = M X'W y with M = (X'WX)^-1, residuals
e = y - X beta, hat matrix H = X M X'W. The working variance Theta is the
identity (clubSandwich's default, also for a weighted fit), or 1/w when the
weights are inverse variances (inverse_var = True).

  CR2 adjustment, per cluster g (T_g = Theta's block for g):
      S   = (I - H) Theta (I - H)'
      A_g = T_g^1/2 [T_g^1/2 S_gg T_g^1/2]^-1/2 T_g^1/2
  variance: V = M [sum_g X_g'W_g A_g e_g e_g'A_g W_g X_g] M

  Bell-McCaffrey degrees of freedom for coefficient j (clubSandwich's
  "Satterthwaite" test): V_jj = sum_g (p_g'e)^2 with p_g = A_g W_g X_g M c_j on
  cluster g's rows (0 elsewhere). If the working model were right, V_jj would
  have mean tr(Omega) and variance 2 tr(Omega^2), Omega = P'S P, so
      df_j = 2 mean^2 / variance = tr(Omega)^2 / tr(Omega^2).
  The t-statistic beta_j / sqrt(V_jj) is compared with t(df_j).

References (docs/references_checked.md):
  Bell, R. M., & McCaffrey, D. F. (2002). Bias reduction in standard errors for linear
    regression with multi-stage samples. Survey Methodology, 28(2), 169–181.
  Pustejovsky, J. E., & Tipton, E. (2018). Small-sample methods for cluster-robust variance
    estimation and hypothesis testing in fixed effects models. Journal of Business & Economic
    Statistics, 36(4), 672–683. https://doi.org/10.1080/07350015.2016.1247004
"""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R_CHECK = Path(__file__).resolve().parent / "cr2_check.R"


def _inv_sqrt(S, tol=1e-12):
    """Symmetric inverse square root (a pseudo-inverse if S is singular)."""
    vals, vecs = np.linalg.eigh((S + S.T) / 2)
    keep = vals > tol * max(vals.max(), 0)
    root = np.zeros_like(vals)
    root[keep] = 1 / np.sqrt(vals[keep])
    return (vecs * root) @ vecs.T


def cr2(y, X, cluster, weights=None, inverse_var=False):
    """CR2 variance, Bell-McCaffrey df and t-tests for every coefficient.
    Returns beta, vcov, se, df, t, p (two-sided)."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    theta = 1 / w if inverse_var else np.ones(n)

    XW = X * w[:, None]
    M = np.linalg.inv(X.T @ XW)
    beta = M @ (XW.T @ y)
    e = y - X @ beta
    IH = np.eye(n) - X @ M @ XW.T
    S = IH @ (theta[:, None] * IH.T)

    ids, pos = np.unique(np.asarray(cluster), return_inverse=True)
    E = np.zeros((k, n))                     # column block g: X_g'W_g A_g
    for g in range(len(ids)):
        rows = np.flatnonzero(pos == g)
        root = np.sqrt(theta[rows])
        A = root[:, None] * _inv_sqrt(root[:, None] * S[np.ix_(rows, rows)] * root) * root
        E[:, rows] = XW[rows].T @ A
    components = np.zeros((k, len(ids)))
    np.add.at(components.T, pos, (E * e).T)
    vcov = M @ components @ components.T @ M

    Q = M @ E                                # row j: p_j's values, row by row
    df = np.empty(k)
    for j in range(k):
        P = np.zeros((n, len(ids)))
        P[np.arange(n), pos] = Q[j]
        omega = P.T @ S @ P
        df[j] = np.trace(omega) ** 2 / (omega ** 2).sum()

    se = np.sqrt(np.diag(vcov))
    t = beta / se
    return {"beta": beta, "vcov": vcov, "se": se, "df": df, "t": t,
            "p": 2 * stats.t.sf(np.abs(t), df)}


def mde(se, df, alpha=0.05, power=0.80):
    """Minimum detectable effect: (t at 1 - alpha/2 + t at power, df) x SE."""
    df = np.asarray(df, dtype=float)
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * np.asarray(se)


def clubsandwich(data, terms, y, cluster, weight, workdir):
    """R's clubSandwich (coef_test, CR2, Satterthwaite) on the same model:
    case "unweighted", and if weight is given "weighted_identity" (its default
    working variance) and "weighted_inverse_var". One row per case and term,
    the intercept first: case, term, beta, se, df, p."""
    workdir = Path(workdir)
    data_path, out_path = workdir / "cr2_input.csv", workdir / "cr2_output.csv"
    data.to_csv(data_path, index=False, float_format="%.17g")
    subprocess.run(["Rscript", str(R_CHECK), str(data_path), y, cluster, weight or "",
                    str(out_path), *terms], check=True, capture_output=True)
    return pd.read_csv(out_path)
