"""
Statistical Modeling (24AM5PCSML) - AAT
Predicting vehicle CO2 emissions from engine specifications
Authors: Navami Vinod Patil (1BF24AI116), Praneeth Nandan R (1BF24AI136)

Usage:
    python co2_pipeline.py --data CO2_Emissions_Canada.csv
    python co2_pipeline.py --data CO2_Emissions_Canada.csv --final "Random Forest"

Writes everything to ./results (tables/, figures/, summaries, final_model.joblib, meta.json).
"""
import argparse, json, os, time, warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (ElasticNet, Lasso, LinearRegression, Ridge,
                                  lasso_path)
from sklearn.feature_selection import RFE
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     RandomizedSearchCV)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

warnings.filterwarnings("ignore")
SEED = 42
RENAME = {
    "Make": "make", "Model": "model", "Vehicle Class": "vehicle_class",
    "Engine Size(L)": "engine_size", "Cylinders": "cylinders",
    "Transmission": "transmission", "Fuel Type": "fuel_type",
    "Fuel Consumption City (L/100 km)": "fc_city",
    "Fuel Consumption Hwy (L/100 km)": "fc_hwy",
    "Fuel Consumption Comb (L/100 km)": "fc_comb",
    "CO2 Emissions(g/km)": "co2",
}
NUM = ["engine_size", "cylinders"]
CAT_P1 = ["fuel_type", "trans_group"]            # Phase 1 MLR categorical set
CAT_ALL = ["fuel_type", "trans_group", "vehicle_class"]
ALL_FEATS = NUM + CAT_ALL

OUT = "results"
LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(str(msg))


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/figures/{name}", dpi=150)
    plt.close()


def save_table(df, name, index=True):
    df.to_csv(f"{OUT}/tables/{name}", index=index)


# --------------------------------------------------------------------------- data
def load(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.rename(columns=RENAME)
    need = ["make", "model", "vehicle_class", "engine_size", "cylinders",
            "transmission", "fuel_type", "co2"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"Missing columns {miss}. Found: {list(df.columns)}")
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log(f"Rows read: {n0}; duplicates removed: {n0 - len(df)}; rows kept: {len(df)}")
    log(f"Missing values per column:\n{df.isna().sum()[df.isna().sum() > 0]}")
    df = df.dropna(subset=need).reset_index(drop=True)
    df["trans_group"] = df["transmission"].str.extract(r"^([A-Za-z]+)")[0].str.upper()
    df["group"] = df["make"].astype(str) + "_" + df["model"].astype(str)
    log(f"Distinct vehicle models (groups): {df['group'].nunique()}")
    log(f"Fuel types:\n{df['fuel_type'].value_counts()}")
    log(f"Transmission groups:\n{df['trans_group'].value_counts()}")
    return df


def dummies(df, cats):
    return pd.get_dummies(df[NUM + cats], columns=cats, drop_first=True, dtype=float)


# --------------------------------------------------------------------------- phase 1
def eda(df):
    cols = [c for c in ["co2", "engine_size", "cylinders", "fc_city", "fc_hwy", "fc_comb"] if c in df]
    d = df[cols].describe().T
    d["skew"] = df[cols].skew()
    d["kurtosis"] = df[cols].kurt()
    save_table(d, "t01_descriptives.csv")
    log("Descriptive statistics:\n" + d.round(3).to_string())

    plt.figure(figsize=(6, 4)); plt.hist(df.co2, bins=40, edgecolor="k")
    plt.xlabel("CO2 (g/km)"); plt.ylabel("Count"); plt.title("Distribution of CO2 emissions")
    save_fig("fig01_co2_distribution.png")

    order = df.groupby("fuel_type").co2.median().sort_values().index
    plt.figure(figsize=(6, 4))
    plt.boxplot([df.loc[df.fuel_type == f, "co2"] for f in order])
    plt.xticks(range(1, len(order) + 1), order)
    plt.xlabel("Fuel type"); plt.ylabel("CO2 (g/km)"); plt.title("CO2 by fuel type")
    save_fig("fig02_co2_by_fuel_type.png")

    plt.figure(figsize=(6, 4)); plt.scatter(df.engine_size, df.co2, s=6, alpha=0.4)
    plt.xlabel("Engine size (L)"); plt.ylabel("CO2 (g/km)"); plt.title("Engine size vs CO2")
    save_fig("fig03_engine_vs_co2.png")

    c = df[cols].corr()
    plt.figure(figsize=(6.5, 5.5)); plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right"); plt.yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(); plt.title("Correlation heatmap")
    save_fig("fig04_correlation_heatmap.png")
    save_table(c, "t01b_correlations.csv")


def simple_and_multiple(df):
    y = df["co2"]
    Xs = sm.add_constant(df[["engine_size"]])
    slr = sm.OLS(y, Xs).fit()
    open(f"{OUT}/ols_slr_summary.txt", "w").write(str(slr.summary()))
    log(f"\nSLR: slope={slr.params['engine_size']:.3f}, R2={slr.rsquared:.4f}, "
        f"95% CI={slr.conf_int().loc['engine_size'].round(3).tolist()}, "
        f"RMSE={np.sqrt(slr.mse_resid):.3f}")
    plt.figure(figsize=(6, 4)); plt.scatter(df.engine_size, y, s=6, alpha=0.4)
    xs = np.linspace(df.engine_size.min(), df.engine_size.max(), 50)
    plt.plot(xs, slr.params["const"] + slr.params["engine_size"] * xs, "r")
    plt.xlabel("Engine size (L)"); plt.ylabel("CO2 (g/km)"); plt.title("Simple linear regression")
    save_fig("fig05_slr_fit.png")

    Xd = dummies(df, CAT_P1)
    Xm = sm.add_constant(Xd)
    mlr = sm.OLS(y, Xm).fit()
    open(f"{OUT}/ols_mlr_summary.txt", "w").write(str(mlr.summary()))
    log(f"MLR: R2={mlr.rsquared:.4f}, adjR2={mlr.rsquared_adj:.4f}, F={mlr.fvalue:.1f} "
        f"(p={mlr.f_pvalue:.3g}), AIC={mlr.aic:.1f}, BIC={mlr.bic:.1f}, RMSE={np.sqrt(mlr.mse_resid):.3f}")
    ft = sm.stats.anova_lm(slr, mlr)
    save_table(ft, "t02_nested_F_test.csv")
    log("Nested F-test (SLR vs MLR):\n" + ft.to_string())
    robust = mlr.get_robustcov_results("HC3")
    open(f"{OUT}/ols_mlr_HC3_summary.txt", "w").write(str(robust.summary()))
    return slr, mlr, Xd, y


def diagnostics(model, name, fig_name, y_label="residual"):
    resid, fitted = model.resid, model.fittedvalues
    rows = []
    sample = resid.sample(min(5000, len(resid)), random_state=SEED)
    sw = stats.shapiro(sample)
    jb = stats.jarque_bera(resid)
    bp = het_breuschpagan(resid, model.model.exog)
    dw = durbin_watson(resid)
    infl = model.get_influence()
    cooks = infl.cooks_distance[0]
    n_infl = int((cooks > 4 / len(resid)).sum())
    cond = np.linalg.cond(model.model.exog)
    rows += [("Shapiro-Wilk W", sw.statistic, sw.pvalue), ("Jarque-Bera", jb.statistic, jb.pvalue),
             ("Breusch-Pagan LM", bp[0], bp[1]), ("Durbin-Watson", dw, np.nan),
             ("Cook's D > 4/n (count)", n_infl, np.nan), ("Condition number", cond, np.nan),
             ("Residual skewness", stats.skew(resid), np.nan), ("Residual kurtosis", stats.kurtosis(resid), np.nan)]
    t = pd.DataFrame(rows, columns=["test", "statistic", "p_value"])
    log(f"\nAssumption tests ({name}):\n" + t.round(4).to_string(index=False))

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].scatter(fitted, resid, s=5, alpha=0.4); ax[0, 0].axhline(0, color="r")
    ax[0, 0].set(xlabel="Fitted", ylabel="Residual", title="Residuals vs fitted (linearity)")
    sm.qqplot(resid, line="s", ax=ax[0, 1], markersize=3); ax[0, 1].set_title("Q-Q plot (normality)")
    ax[1, 0].scatter(fitted, np.sqrt(np.abs(resid / resid.std())), s=5, alpha=0.4)
    ax[1, 0].set(xlabel="Fitted", ylabel="sqrt|std resid|", title="Scale-location (homoscedasticity)")
    ax[1, 1].stem(cooks, markerfmt=",", basefmt=" "); ax[1, 1].axhline(4 / len(resid), color="r", ls="--")
    ax[1, 1].set(xlabel="Observation", ylabel="Cook's D", title="Influence")
    save_fig(fig_name)
    return t


def vif_table(Xd, extra_name=""):
    Xc = sm.add_constant(Xd).values
    v = pd.DataFrame({"variable": Xd.columns,
                      "VIF": [variance_inflation_factor(Xc, i) for i in range(1, Xc.shape[1])]})
    log(f"\nVIF {extra_name}:\n" + v.round(3).to_string(index=False))
    return v


def phase1(df):
    log("\n================ PHASE 1 ================")
    eda(df)
    slr, mlr, Xd, y = simple_and_multiple(df)

    t = diagnostics(mlr, "MLR", "fig06_mlr_diagnostics.png")
    v = vif_table(Xd, "(MLR)")
    save_table(v, "vif.csv", index=False)

    # remedy: log target
    mlr_log = sm.OLS(np.log(y), sm.add_constant(Xd)).fit()
    open(f"{OUT}/ols_mlr_logtarget_summary.txt", "w").write(str(mlr_log.summary()))
    t_log = diagnostics(mlr_log, "MLR log-target", "fig07_log_mlr_diagnostics.png")
    both = t.merge(t_log, on="test", suffixes=("_original", "_log_target"))
    save_table(both, "assumption_tests.csv", index=False)

    # benchmark with fuel consumption (shows why it is excluded)
    if "fc_comb" in df:
        Xb = sm.add_constant(pd.concat([Xd, df[["fc_comb"]]], axis=1))
        bm = sm.OLS(y, Xb).fit()
        vb = vif_table(pd.concat([Xd, df[["fc_comb"]]], axis=1), "(benchmark with fuel consumption)")
        with open(f"{OUT}/benchmark_with_fuel_consumption.txt", "w") as f:
            f.write(f"R2 = {bm.rsquared:.5f}\nAdj R2 = {bm.rsquared_adj:.5f}\nMax VIF = {vb.VIF.max():.2f}\n\n")
            f.write(str(bm.summary()))
        log(f"Benchmark with fuel consumption: R2={bm.rsquared:.4f}, max VIF={vb.VIF.max():.1f}")

    # estimator validation: grouped CV of OLS
    groups = df["group"].values
    gkf = GroupKFold(n_splits=10)
    Xm = sm.add_constant(Xd).values
    ci = list(Xd.columns).index("engine_size") + 1
    rows = []
    for k, (tr, te) in enumerate(gkf.split(Xm, y, groups), 1):
        b = np.linalg.lstsq(Xm[tr], y.values[tr], rcond=None)[0]
        rmse = np.sqrt(np.mean((y.values[te] - Xm[te] @ b) ** 2))
        rows.append((k, b[ci], rmse))
    cvs = pd.DataFrame(rows, columns=["fold", "engine_size_coef", "test_rmse"])
    save_table(cvs, "cv_stability.csv", index=False)
    log("\nGrouped 10-fold CV of OLS:\n" + cvs.describe().loc[["mean", "std", "min", "max"]].round(4).to_string())

    # bootstrap: rows (pairs) and clusters (vehicle models)
    rng = np.random.default_rng(SEED)
    yv, n = y.values, len(y)
    B = 1000

    def coef(rows_idx):
        return np.linalg.lstsq(Xm[rows_idx], yv[rows_idx], rcond=None)[0][ci]

    boot_rows = np.array([coef(rng.integers(0, n, n)) for _ in range(B)])
    gidx = df.groupby("group").indices
    ug = np.array(list(gidx.keys()))
    boot_clu = np.array([coef(np.concatenate([gidx[g] for g in rng.choice(ug, len(ug))])) for _ in range(B)])
    est = mlr.params["engine_size"]
    ols_ci = mlr.conf_int().loc["engine_size"].values
    hc3 = mlr.get_robustcov_results("HC3")
    hc3_se = hc3.bse[ci]
    res = pd.DataFrame([
        ["Analytical OLS", est, mlr.bse["engine_size"], ols_ci[0], ols_ci[1]],
        ["HC3 robust OLS", est, hc3_se, est - 1.96 * hc3_se, est + 1.96 * hc3_se],
        ["Row bootstrap", boot_rows.mean(), boot_rows.std(ddof=1), *np.percentile(boot_rows, [2.5, 97.5])],
        ["Cluster bootstrap", boot_clu.mean(), boot_clu.std(ddof=1), *np.percentile(boot_clu, [2.5, 97.5])],
    ], columns=["method", "estimate", "std_error", "ci_low", "ci_high"])
    save_table(res, "bootstrap_ci.csv", index=False)
    log("\nEngine-size coefficient intervals:\n" + res.round(3).to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for a, b, t_ in zip(ax, [boot_rows, boot_clu], ["Row bootstrap", "Cluster bootstrap (by vehicle model)"]):
        a.hist(b, bins=40, edgecolor="k"); a.axvline(est, color="r")
        a.axvline(np.percentile(b, 2.5), color="k", ls="--"); a.axvline(np.percentile(b, 97.5), color="k", ls="--")
        a.set(title=t_, xlabel="Engine-size coefficient (g/km per L)")
    save_fig("fig08_bootstrap_engine_size.png")


# --------------------------------------------------------------------------- phase 2
def prep(num, cat):
    parts = [("num", StandardScaler(), num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    return ColumnTransformer(parts)


def pipe(est, num, cat):
    return Pipeline([("prep", prep(num, cat)), ("m", est)])


def metrics(y_true, y_pred):
    return dict(RMSE=np.sqrt(mean_squared_error(y_true, y_pred)), MAE=mean_absolute_error(y_true, y_pred),
                R2=r2_score(y_true, y_pred), MAPE=np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def n_features(est, X):
    core = est.regressor_ if hasattr(est, "regressor_") else est
    return core.named_steps["prep"].transform(X.head(5)).shape[1]


def feature_group(col, feats):
    return max((f for f in feats if col == f or col.startswith(f + "_")), key=len)


def phase2(df, final_choice):
    log("\n================ PHASE 2 ================")
    X, y, groups = df[ALL_FEATS], df["co2"], df["group"]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups.iloc[tr]
    log(f"Train rows {len(tr)} ({gtr.nunique()} models) | Test rows {len(te)} ({groups.iloc[te].nunique()} unseen models)")
    gk5, gk10 = GroupKFold(n_splits=5), GroupKFold(n_splits=10)
    scoring = "neg_root_mean_squared_error"

    # ---- feature selection (on training data, dummy level, mapped back to original features)
    D = pd.get_dummies(Xtr, columns=CAT_ALL, drop_first=True, dtype=float)
    Dz = pd.DataFrame(StandardScaler().fit_transform(D), columns=D.columns, index=D.index)
    sel = pd.DataFrame(index=ALL_FEATS)
    corr = Dz.apply(lambda c: abs(np.corrcoef(c, ytr)[0, 1]))
    sel["abs_corr_max"] = corr.groupby([feature_group(c, ALL_FEATS) for c in corr.index]).max()
    sel["corr_filter"] = (sel["abs_corr_max"] > 0.2).astype(int)

    cur = list(D.columns)
    while len(cur) > 1:
        Xc = sm.add_constant(D[cur]).values
        vifs = [variance_inflation_factor(Xc, i) for i in range(1, Xc.shape[1])]
        if max(vifs) < 10:
            break
        cur.pop(int(np.argmax(vifs)))
    kept_vif = {feature_group(c, ALL_FEATS) for c in cur}
    sel["vif_filter"] = [int(f in kept_vif) for f in ALL_FEATS]

    rfe = RFE(LinearRegression(), n_features_to_select=max(4, D.shape[1] // 3)).fit(Dz, ytr)
    kept_rfe = {feature_group(c, ALL_FEATS) for c, k in zip(D.columns, rfe.support_) if k}
    sel["rfe"] = [int(f in kept_rfe) for f in ALL_FEATS]

    lasso_cv = GridSearchCV(Lasso(max_iter=20000), {"alpha": np.logspace(-3, 1, 25)},
                            cv=gk5, scoring=scoring).fit(Dz, ytr, groups=gtr)
    nz = lasso_cv.best_estimator_.coef_ != 0
    kept_l = {feature_group(c, ALL_FEATS) for c, k in zip(D.columns, nz) if k}
    sel["lasso"] = [int(f in kept_l) for f in ALL_FEATS]

    rf0 = pipe(RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1), NUM, CAT_ALL).fit(Xtr, ytr)
    pi = permutation_importance(rf0, Xte, yte, n_repeats=10, random_state=SEED,
                                scoring=scoring, n_jobs=-1)
    sel["rf_perm_importance"] = pd.Series(pi.importances_mean, index=ALL_FEATS)
    sel["rf_perm_std"] = pd.Series(pi.importances_std, index=ALL_FEATS)
    sel["rf_flag"] = (sel["rf_perm_importance"] > 0.05 * sel["rf_perm_importance"].max()).astype(int)
    sel["votes"] = sel[["corr_filter", "vif_filter", "rfe", "lasso", "rf_flag"]].sum(axis=1)
    save_table(sel, "feature_selection.csv")
    log("\nFeature selection (1 = kept):\n" + sel.round(3).to_string())
    s = sel["rf_perm_importance"].sort_values()
    plt.figure(figsize=(6, 4)); plt.barh(s.index, s.values, xerr=sel.loc[s.index, "rf_perm_std"])
    plt.xlabel("Increase in RMSE when shuffled (g/km)"); plt.title("Random Forest permutation importance")
    save_fig("fig10_feature_importance.png")

    # ---- regularization paths
    alphas, coefs, _ = lasso_path(Dz, ytr - ytr.mean(), alphas=np.logspace(-3, 1.5, 60))
    ridge_c = np.array([Ridge(alpha=a).fit(Dz, ytr).coef_ for a in alphas])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(alphas, ridge_c); ax[0].set(xscale="log", title="Ridge coefficient path", xlabel="alpha", ylabel="coefficient")
    ax[1].plot(alphas, coefs.T); ax[1].set(xscale="log", title="LASSO coefficient path", xlabel="alpha")
    save_fig("fig09_coef_paths.png")

    # ---- models
    def grid(est, params, cv=gk5):
        return GridSearchCV(est, params, cv=cv, scoring=scoring, n_jobs=-1)

    def rand(est, params, n_iter=12):
        return RandomizedSearchCV(est, params, n_iter=n_iter, cv=gk5, scoring=scoring,
                                  random_state=SEED, n_jobs=-1)

    specs = {
        "Simple LR": pipe(LinearRegression(), ["engine_size"], []),
        "MLR": pipe(LinearRegression(), NUM, CAT_P1),
        "MLR (log target)": TransformedTargetRegressor(regressor=pipe(LinearRegression(), NUM, CAT_P1),
                                                       func=np.log, inverse_func=np.exp),
        "Ridge": grid(pipe(Ridge(), NUM, CAT_ALL), {"m__alpha": np.logspace(-3, 3, 30)}),
        "LASSO": grid(pipe(Lasso(max_iter=20000), NUM, CAT_ALL), {"m__alpha": np.logspace(-4, 0, 25)}),
        "Elastic Net": grid(pipe(ElasticNet(max_iter=20000), NUM, CAT_ALL),
                            {"m__alpha": np.logspace(-4, 0, 12), "m__l1_ratio": [0.1, 0.5, 0.9]}),
        "Decision Tree": grid(pipe(DecisionTreeRegressor(min_samples_leaf=5, random_state=SEED), NUM, CAT_ALL),
                              {"m__max_depth": [4, 6, 8, 10, 12, 16]}),
        "Random Forest": rand(pipe(RandomForestRegressor(random_state=SEED, n_jobs=-1), NUM, CAT_ALL),
                              {"m__n_estimators": [200, 400], "m__max_depth": [None, 10, 20],
                               "m__min_samples_leaf": [1, 2, 5], "m__max_features": [0.5, 0.8, 1.0]}),
        "Gradient Boosting": rand(pipe(GradientBoostingRegressor(random_state=SEED), NUM, CAT_ALL),
                                  {"m__n_estimators": [200, 400, 600], "m__learning_rate": [0.03, 0.05, 0.1],
                                   "m__max_depth": [2, 3, 4], "m__subsample": [0.7, 1.0]}),
    }
    fitted, fold_rmse, rows, best_params = {}, {}, [], {}
    for name, spec in specs.items():
        if isinstance(spec, (GridSearchCV, RandomizedSearchCV)):
            spec.fit(Xtr, ytr, groups=gtr)
            est = clone(spec.best_estimator_)
            best_params[name] = spec.best_params_
        else:
            est = clone(spec)
            best_params[name] = {}
        # grouped 10-fold CV on the training set (tuned params fixed; slightly optimistic, state this in report)
        fr = []
        for a, b in gk10.split(Xtr, ytr, gtr):
            m = clone(est).fit(Xtr.iloc[a], ytr.iloc[a])
            fr.append(np.sqrt(mean_squared_error(ytr.iloc[b], m.predict(Xtr.iloc[b]))))
        fold_rmse[name] = np.array(fr)
        t0 = time.perf_counter(); est.fit(Xtr, ytr); tt = time.perf_counter() - t0
        pred = est.predict(Xte)
        m = metrics(yte, pred)
        adj = np.nan
        if name in ["Simple LR", "MLR", "MLR (log target)", "Ridge", "LASSO", "Elastic Net"]:
            p = 1 if name == "Simple LR" else n_features(est, Xte)
            adj = 1 - (1 - m["R2"]) * (len(yte) - 1) / (len(yte) - p - 1)
        rows.append(dict(model=name, cv_rmse_mean=np.mean(fr), cv_rmse_sd=np.std(fr, ddof=1),
                         test_rmse=m["RMSE"], test_mae=m["MAE"], test_r2=m["R2"], test_adj_r2=adj,
                         test_mape_pct=m["MAPE"], train_time_s=tt))
        fitted[name] = (est, pred)
        log(f"{name:20s} CV RMSE {np.mean(fr):7.3f} ± {np.std(fr, ddof=1):.3f} | "
            f"test RMSE {m['RMSE']:7.3f} MAE {m['MAE']:7.3f} R2 {m['R2']:.4f}  {best_params[name]}")
    comp = pd.DataFrame(rows)
    save_table(comp, "model_comparison.csv", index=False)
    json.dump({k: {a: (float(b) if isinstance(b, (np.floating, float)) else b) for a, b in v.items()}
               for k, v in best_params.items()}, open(f"{OUT}/best_params.json", "w"), indent=2, default=str)

    # regularization table: OLS vs Ridge vs LASSO on standardized numeric coefficients
    ols_std = LinearRegression().fit(Dz, ytr)
    r_alpha = specs["Ridge"].best_params_["m__alpha"]
    l_alpha = specs["LASSO"].best_params_["m__alpha"]
    rc = Ridge(alpha=r_alpha).fit(Dz, ytr); lc = Lasso(alpha=l_alpha, max_iter=20000).fit(Dz, ytr)
    rt = pd.DataFrame({"OLS": ols_std.coef_, "Ridge": rc.coef_, "LASSO": lc.coef_}, index=D.columns)
    save_table(rt, "regularization_coefs.csv")
    log("\nStandardized coefficients (OLS vs Ridge vs LASSO):\n" + rt.loc[NUM].round(3).to_string())

    # paired tests on per-fold RMSE
    best = comp.sort_values("cv_rmse_mean").iloc[0]["model"]
    pt = []
    for other in fold_rmse:
        if other == best:
            continue
        d = fold_rmse[other] - fold_rmse[best]
        try:
            w = stats.wilcoxon(fold_rmse[other], fold_rmse[best]).pvalue
        except ValueError:
            w = np.nan
        pt.append([best, other, d.mean(), w, stats.ttest_rel(fold_rmse[other], fold_rmse[best]).pvalue])
    ptd = pd.DataFrame(pt, columns=["best_model", "compared_with", "mean_rmse_diff", "wilcoxon_p", "paired_t_p"])
    save_table(ptd, "paired_tests.csv", index=False)
    log(f"\nBest CV model: {best}\n" + ptd.round(4).to_string(index=False))

    # figures
    names = list(fitted)
    cols = 3; rws = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(12, 3.6 * rws))
    lim = [yte.min(), yte.max()]
    for a, nme in zip(axs.ravel(), names):
        a.scatter(yte, fitted[nme][1], s=4, alpha=0.4); a.plot(lim, lim, "r")
        a.set(title=nme, xlabel="Actual", ylabel="Predicted")
    for a in axs.ravel()[len(names):]:
        a.axis("off")
    save_fig("fig11_pred_vs_actual.png")
    c2 = comp.sort_values("test_rmse")
    plt.figure(figsize=(7, 4)); plt.barh(c2.model, c2.test_rmse); plt.gca().invert_yaxis()
    plt.xlabel("Test RMSE (g/km), unseen vehicle models"); plt.title("Model comparison")
    save_fig("fig12_model_comparison.png")

    # ---- deployment model
    final = final_choice if final_choice in fitted else best
    log(f"\nModel saved for deployment: {final}")
    deploy = clone(fitted[final][0]).fit(X, y)
    os.makedirs(OUT, exist_ok=True)
    joblib.dump(deploy, f"{OUT}/final_model.joblib")
    meta = dict(model=final, features=ALL_FEATS,
                fuel_types=sorted(df.fuel_type.unique().tolist()),
                trans_groups=sorted(df.trans_group.unique().tolist()),
                vehicle_classes=sorted(df.vehicle_class.unique().tolist()),
                engine_min=float(df.engine_size.min()), engine_max=float(df.engine_size.max()),
                cyl_values=sorted(int(c) for c in df.cylinders.unique()),
                test_rmse=float(comp.set_index("model").loc[final, "test_rmse"]),
                test_r2=float(comp.set_index("model").loc[final, "test_r2"]))
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--final", default=None, help="model name to deploy (default: lowest CV RMSE)")
    args = ap.parse_args()
    os.makedirs(f"{OUT}/tables", exist_ok=True)
    os.makedirs(f"{OUT}/figures", exist_ok=True)
    df = load(args.data)
    phase1(df)
    phase2(df, args.final)
    open(f"{OUT}/summary_log.txt", "w").write("\n".join(LOG_LINES))
    print("\nDone. Outputs are in ./results")


if __name__ == "__main__":
    main()
