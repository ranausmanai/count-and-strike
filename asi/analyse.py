"""ASI 2027: run the pre-registered tests (PREREGISTRATION_ASI.md). Discovery = NWSL, confirmation = WSL.
Reads data/skillcorner/proc/*.parquet, writes results/asi_results.json and results/asi_thresholds.json (aggregates only)."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__))
import sc

PROC = os.path.join(sc.DATA, "proc"); RES = os.path.join(sc.ROOT, "results")
DISC, CONF = "NWSL", "Women's Super League"
LEAGUES = (DISC, CONF)


def cell_diff(d, t, y, cells):
    """Like-for-like difference in mean y (treated - control) within cells; SE clustered by match (cell-level variance fallback)."""
    d = d.dropna(subset=[y]).copy()
    if not len(d):
        return dict(est=np.nan, se=np.nan, n_t=0, n_c=0)
    d["_c"] = d[cells].astype(str).agg("|".join, axis=1); d["_t"] = d[t].astype(int)
    g = d.groupby(["_c", "_t"])[y].agg(["mean", "var", "size"]).unstack("_t").dropna()
    if not len(g):
        return dict(est=np.nan, se=np.nan, n_t=0, n_c=0)
    g = g[(g[("size", 1)] >= 3) & (g[("size", 0)] >= 3)]
    if not len(g):
        return dict(est=np.nan, se=np.nan, n_t=0, n_c=0)
    w = np.minimum(g[("size", 1)], g[("size", 0)]); w = w / w.sum()
    est = float(((g[("mean", 1)] - g[("mean", 0)]) * w).sum())
    se = float(np.sqrt((w ** 2 * (g[("var", 1)].fillna(0) / g[("size", 1)] + g[("var", 0)].fillna(0) / g[("size", 0)])).sum()))
    return dict(est=est, se=se, n_t=int(g[("size", 1)].sum()), n_c=int(g[("size", 0)].sum()), cells=int(len(g)))


def aipw(d, t, y, feats):
    """Cross-fitted doubly robust ATE with match-clustered SE."""
    d = d.dropna(subset=[y]).reset_index(drop=True)
    if not len(d):
        return dict(est=np.nan, se=np.nan, n_t=0, n_c=0)
    X = d[feats].apply(lambda c: c.astype("category").cat.codes if c.dtype == object or str(c.dtype) == "bool" else c).astype(float).values
    T = d[t].astype(int).values; Y = d[y].astype(float).values; n = len(d)
    if T.sum() < 30 or (1 - T).sum() < 30 or d.match_id.nunique() < 10:
        return dict(est=np.nan, se=np.nan, n_t=int(T.sum()), n_c=int((1 - T).sum()))
    e = np.zeros(n); m1 = np.zeros(n); m0 = np.zeros(n)
    for tr, te in GroupKFold(5).split(X, T, d.match_id):
        e[te] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20).fit(X[tr], T[tr]).predict_proba(X[te])[:, 1]
        for tv, mm in ((1, m1), (0, m0)):
            s = tr[T[tr] == tv]
            mm[te] = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20).fit(X[s], Y[s]).predict(X[te])
    e = np.clip(e, 0.05, 0.95)
    phi = m1 - m0 + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e); th = phi.mean()
    cl = pd.Series(phi - th).groupby(d.match_id.values).sum()
    return dict(est=float(th), se=float(np.sqrt((cl ** 2).sum()) / n), n_t=int(T.sum()), n_c=int((1 - T).sum()))


def p1(r):
    return float(norm.sf(r["est"] / r["se"])) if r.get("se") and r["se"] > 0 and r["est"] == r["est"] else np.nan


def test(D, t, y, cells, feats, placebo=("pre_box", "pre_xt"), det=None):
    """Full battery for one hypothesis: like-for-like, AIPW, placebo, detected-only, in both leagues, then the verdict."""
    out = {}
    for lg in LEAGUES:
        d = D[D.comp == lg]
        r = dict(cell=cell_diff(d, t, y, cells), aipw=aipw(d, t, y, feats))
        r["placebo"] = {p: aipw(d, t, p, feats) for p in placebo if p in d}
        if det is not None:
            r["detected_only"] = cell_diff(d[d[det].astype(bool)], t, y, cells)
        for k in ("cell", "aipw"):
            r[k]["p1"] = p1(r[k])
        out[lg] = r
    a, b = out[DISC], out[CONF]
    plc_fail = any((v["est"] == v["est"]) and v["se"] > 0 and v["est"] / v["se"] > 1.645 for lg in LEAGUES for v in out[lg]["placebo"].values())
    det_ok = True
    if det is not None:
        det_ok = all(np.sign(out[lg]["detected_only"]["est"]) == np.sign(out[lg]["cell"]["est"]) for lg in LEAGUES if out[lg]["detected_only"]["est"] == out[lg]["detected_only"]["est"])
    out["verdict"] = dict(
        discovered=bool(a["cell"]["est"] > 0 and a["cell"]["p1"] < .05),
        replicated=bool(a["cell"]["est"] > 0 and a["cell"]["p1"] < .05 and b["cell"]["est"] > 0 and b["cell"]["p1"] < .05),
        aipw_holds=bool(a["aipw"]["est"] > 0 and b["aipw"]["est"] > 0 and a["aipw"].get("p1", 1) < .05 and b["aipw"].get("p1", 1) < .05),
        placebo_clean=not plc_fail, detected_consistent=bool(det_ok))
    out["verdict"]["finding"] = bool(all(out["verdict"][k] for k in ("replicated", "aipw_holds", "placebo_clean", "detected_consistent")))
    return out


def show(name, r):
    v = r["verdict"]; s = []
    for lg in LEAGUES:
        c, a = r[lg]["cell"], r[lg]["aipw"]
        s.append(f"{lg[:4]}: cell {c['est']:+.4f}±{c['se']:.4f} (n {c.get('n_t', 0)}/{c.get('n_c', 0)}) aipw {a['est']:+.4f}±{a['se']:.4f}")
    print(f"{name:34s} | " + " | ".join(s) + f" | disc={v['discovered']} repl={v['replicated']} aipw={v['aipw_holds']} placebo={v['placebo_clean']} det={v['detected_consistent']} => FINDING={v['finding']}", flush=True)


def boot_mean(d, col, B=1000, seed=0):
    g = d.groupby("match_id")[col].agg(["sum", "size"]); rng = np.random.default_rng(seed); k = len(g)
    idx = rng.integers(0, k, (B, k)); m = g["sum"].values[idx].sum(1) / g["size"].values[idx].sum(1)
    return float(g["sum"].sum() / g["size"].sum()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    S = pd.read_parquet(os.path.join(PROC, "switches.parquet")); P = pd.read_parquet(os.path.join(PROC, "spells.parquet"))
    L = pd.read_parquet(os.path.join(PROC, "longballs.parquet")); G = pd.read_parquet(os.path.join(PROC, "lags.parquet")); MT = pd.read_parquet(os.path.join(PROC, "matches.parquet"))
    R = {"n": {lg: dict(matches=int((MT.comp == lg).sum()), switches_direct=int(((S.comp == lg) & (S.kind == "direct")).sum()), switches_relayed=int(((S.comp == lg) & (S.kind == "relayed")).sum()),
                        side_spell_possessions=int((P.comp == lg).sum()), long_balls=int((L.comp == lg).sum())) for lg in LEAGUES}}
    print(R["n"])
    for D in (S, P, L):
        for c in ("pre_box", "box10", "box15", "shot10", "shot15", "retained", "lead_to_shot"):
            if c in D:
                D[c] = D[c].astype(float)
        D["pressure"] = D.pressure.fillna("none"); D["def_phase"] = D.def_phase.fillna("na"); D["game_state"] = D.game_state.fillna("na")
    # ---------- thresholds from NWSL non-outcome distributions ----------
    S["bait"] = S.side_time >= 3.0; S["dband"] = pd.cut(S.dist, [0, 35, 45, 200], labels=False)
    S["space_kept"] = S.space_rec - S.space_rel; S["absy"] = S.y_rec.abs(); S["lat_band"] = pd.cut(S.lateral, [0, 32, 40, 200], labels=False)
    dirn = S[(S.kind == "direct")]
    med = dirn[dirn.comp == DISC].groupby(["dband", "high"]).flight.median()
    S["fast"] = S.flight < pd.MultiIndex.from_frame(S[["dband", "high"]]).map(med.to_dict()).values.astype(float)
    L = L[~L.set_piece.astype(bool)].copy(); L["bal"] = (L.att_arr - L.def_arr).clip(-2, 2); L["dband"] = pd.cut(L.pass_dist, [0, 36, 44, 200], labels=False)
    H = L[L.zmax >= 3.0].copy()
    medL = H[H.comp == DISC].groupby("dband").flight.median(); H["slow"] = H.flight > H.dband.map(medL).astype(float)
    H["wide"] = H.land_y.abs() >= 18.0; H["zone"] = pd.cut(H.land_x, [-60, 0, 17.5, 60], labels=False)
    json.dump(dict(switch_flight_median_s={str(k): float(v) for k, v in med.items()}, longball_flight_median_s={str(k): float(v) for k, v in medL.items()}, high_ball_zmax_m=3.0,
                   side_m=9.0, lateral_m=25.0, bait_s=3.0, wide_land_y_m=18.0), open(os.path.join(RES, "asi_thresholds.json"), "w"), indent=1)
    # ================= A. the bait =================
    fs = ["x", "y", "x_rec", "absy", "lateral", "flight", "high", "def_phase", "game_state", "pressure", "kind", "side_time", "passer_sep"]
    R["A1_bait_more_space"] = test(dirn.assign(bait=dirn.side_time >= 3.0), "bait", "space_rec", ["third", "def_phase"], ["x", "y", "x_rec", "lateral", "flight", "high", "def_phase", "game_state", "pressure"], det="rec_det")
    show("A1 bait -> space at reception (m)", R["A1_bait_more_space"])
    R["A2_block_lag"] = {lg: dict(zip(("lag_s", "lo", "hi"), boot_mean(G[G.comp == lg], "lag_s")), slope=boot_mean(G[G.comp == lg], "slope")[0], team_matches=int((G.comp == lg).sum())) for lg in LEAGUES}
    print("A2 lag", R["A2_block_lag"])
    B = S[S.bait].copy(); B["in_window"] = B.t_fwd.notna() & (B.recovery > 0) & (B.t_fwd <= B.recovery)
    fa3 = fs + ["space_rec", "n_def_ahead", "rx_sep"]
    R["A3_window_box"] = test(B, "in_window", "box10", ["third", "def_phase", "kind"], fa3, det="rec_det"); show("A3 forward inside window -> box", R["A3_window_box"])
    R["A3_window_shot"] = test(B, "in_window", "shot10", ["third", "def_phase", "kind"], fa3, det="rec_det"); show("A3 forward inside window -> shot", R["A3_window_shot"])
    Bf = B[B.t_fwd.notna()].copy()  # among receivers who DID go forward: inside vs outside the window (isolates timing from the choice to go forward)
    R["A3b_timing_among_forward"] = test(Bf, "in_window", "box10", ["third", "kind"], fa3, det="rec_det"); show("A3b timing among forward actions", R["A3b_timing_among_forward"])
    d4 = S[S.kind == "direct"]; f4 = ["x", "y", "x_rec", "absy", "lateral", "dist", "high", "def_phase", "game_state", "pressure", "side_time", "passer_sep", "space_rel"]
    for y in ("space_kept", "space_rec", "box10", "shot10"):
        R["A4_fast_" + y] = test(d4, "fast", y, ["third", "def_phase", "dband", "high"], f4, det="rec_det"); show("A4 fast switch -> " + y, R["A4_fast_" + y])
    S["direct"] = S.kind == "direct"; f5 = ["x", "y", "x_rec", "absy", "lateral", "def_phase", "game_state", "pressure", "side_time", "passer_sep", "space_rel"]
    for y in ("space_rec", "box10", "shot10"):
        R["A5_direct_" + y] = test(S, "direct", y, ["third", "def_phase", "lat_band"], f5, det="rec_det"); show("A5 direct vs relayed -> " + y, R["A5_direct_" + y])
    Q = P[P.far_ok.astype(bool)].copy(); Q["absy"] = Q.y.abs()
    f6 = ["x", "absy", "side_time", "far_best_xpass", "far_best_xt", "best_other_xt", "n_options", "passer_sep", "def_phase", "game_state", "pressure"]
    R["A6_missed_switch_box"] = test(Q, "took_switch", "box15", ["third", "def_phase"], f6); show("A6 play the far option -> box", R["A6_missed_switch_box"])
    R["A6_missed_switch_shot"] = test(Q, "took_switch", "shot15", ["third", "def_phase"], f6); show("A6 play the far option -> shot", R["A6_missed_switch_shot"])
    R["A6_usage"] = {lg: dict(spell_possessions=int((P.comp == lg).sum()), far_option_exists=float(P[P.comp == lg].far_ok.mean()), taken_when_exists=float(Q[Q.comp == lg].took_switch.mean()),
                              per_team_match=float((Q.comp == lg).sum() / max(1, 2 * (MT.comp == lg).sum()))) for lg in LEAGUES}
    print("A6 usage", R["A6_usage"])
    # ================= B. second balls =================
    R["B1_retention_by_balance"] = {lg: {int(b): dict(zip(("ret", "lo", "hi"), boot_mean(g, "retained")), n=int(len(g))) for b, g in H[H.comp == lg].groupby("bal")} for lg in LEAGUES}
    print("B1", {lg: {b: (round(v["ret"], 3), v["n"]) for b, v in R["B1_retention_by_balance"][lg].items()} for lg in LEAGUES})
    fb = ["x", "y", "land_x", "land_y", "pass_dist", "flight", "zmax", "def_phase", "game_state", "pressure", "team_len", "team_wid", "goal_kick"]
    R["B1_plus1_vs_level"] = test(H[H.bal.isin([0, 1])].assign(plus1=lambda d: d.bal == 1), "plus1", "retained", ["zone", "def_phase", "dband"], fb); show("B1 +1 vs level -> retention", R["B1_plus1_vs_level"])
    R["B1_plus2_vs_plus1"] = test(H[H.bal.isin([1, 2])].assign(plus2=lambda d: d.bal == 2), "plus2", "retained", ["zone", "dband"], fb); show("B1 +2 vs +1 -> retention", R["B1_plus2_vs_plus1"])
    H["runner"] = H.att_arrived >= 1; H["already"] = H.att_already >= 1
    fb2 = fb + ["att_already", "def_already", "def_arrived", "tgt_in"]
    R["B2_arriving_runner"] = test(H, "runner", "retained", ["zone", "def_phase", "dband"], fb2); show("B2 arriving runner -> retention", R["B2_arriving_runner"])
    R["B2_already_there"] = test(H, "already", "retained", ["zone", "def_phase", "dband"], fb + ["att_arrived", "def_already", "def_arrived", "tgt_in"]); show("B2 player already there -> retention", R["B2_already_there"])
    R["B2_composition"] = {lg: {k: float(H[(H.comp == lg) & (H.bal >= 1)][k].mean()) for k in ("tgt_in", "att_already", "att_arrived", "def_already", "def_arrived")} for lg in LEAGUES}
    R["B2_closing"] = {lg: {k: float(H[H.comp == lg][k].mean()) for k in ("att_kick", "att_arr", "def_kick", "def_arr")} for lg in LEAGUES}
    print("B2 composition at +1", R["B2_composition"], "closing", R["B2_closing"])
    H["quick"] = ~H.slow; H["bal_f"] = H.bal.astype(float)
    fb3 = ["x", "y", "land_x", "land_y", "pass_dist", "def_phase", "game_state", "pressure", "team_len", "team_wid", "goal_kick"]
    R["B3_quick_balance"] = test(H, "quick", "bal_f", ["zone", "def_phase", "dband"], fb3); show("B3 shorter flight -> balance", R["B3_quick_balance"])
    R["B3_quick_retention"] = test(H, "quick", "retained", ["zone", "def_phase", "dband"], fb3); show("B3 shorter flight -> retention", R["B3_quick_retention"])
    H["plus"] = (H.bal >= 1).astype(float)
    R["B4_wide_plus1"] = test(H, "wide", "plus", ["zone", "def_phase", "dband"], ["x", "y", "land_x", "pass_dist", "flight", "def_phase", "game_state", "pressure", "team_len", "team_wid", "goal_kick"]); show("B4 wide target -> reach +1", R["B4_wide_plus1"])
    R["B4_wide_retention"] = test(H, "wide", "retained", ["zone", "def_phase", "dband"], ["x", "y", "land_x", "pass_dist", "flight", "def_phase", "game_state", "pressure", "team_len", "team_wid", "goal_kick"]); show("B4 wide target -> retention", R["B4_wide_retention"])
    K = H[(H.retained == 1) & H.bal.isin([0, 1, 2])].assign(plus=lambda d: d.bal >= 1)
    R["B5_payoff_box"] = test(K, "plus", "box15", ["zone", "def_phase"], fb); show("B5 +1 (kept) -> box in 15 s", R["B5_payoff_box"])
    R["B5_payoff_shot"] = test(K, "plus", "shot15", ["zone", "def_phase"], fb); show("B5 +1 (kept) -> shot in 15 s", R["B5_payoff_shot"])
    R["B5_all_box"] = test(H[H.bal.isin([0, 1, 2])].assign(plus=lambda d: d.bal >= 1), "plus", "box15", ["zone", "def_phase", "dband"], fb); show("B5 +1 (all balls) -> box in 15 s", R["B5_all_box"])
    # ================= C. game state (report only) =================
    C = {}
    for gs in ("winning", "drawing", "losing"):
        C[gs] = dict(B1_plus1=[cell_diff(H[(H.comp == lg) & (H.game_state == gs) & H.bal.isin([0, 1])].assign(p=lambda d: d.bal == 1), "p", "retained", ["zone"]) for lg in LEAGUES],
                     share_plus=[float(H[(H.comp == lg) & (H.game_state == gs)].plus.mean()) for lg in LEAGUES],
                     A6_taken=[float(Q[(Q.comp == lg) & (Q.game_state == gs)].took_switch.mean()) for lg in LEAGUES])
    R["C_game_state"] = C
    json.dump(R, open(os.path.join(RES, "asi_results.json"), "w"), indent=1, default=float)
    print("saved")


if __name__ == "__main__":
    main()
