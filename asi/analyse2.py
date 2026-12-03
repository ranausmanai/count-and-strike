"""ASI 2027 addendum tests (PREREGISTRATION_ASI_ADDENDUM.md): what converts a switch (D) and the nest (E).
NWSL = exploratory, WSL = the single confirmation. Writes results/asi_results_addendum.json (aggregates only)."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf
sys.path.insert(0, os.path.dirname(__file__))
from analyse import PROC, RES, DISC, CONF, LEAGUES, cell_diff, aipw, p1


def battery(D, t, y, cells, feats, det=None):
    out = {}
    for lg in LEAGUES:
        d = D[D.comp == lg]
        r = dict(cell=cell_diff(d, t, y, cells), aipw=aipw(d, t, y, feats), placebo={p: aipw(d, t, p, feats) for p in ("pre_box", "pre_xt")},
                 rate_t=float(d[d[t].astype(bool)][y].mean()), rate_c=float(d[~d[t].astype(bool)][y].mean()))
        if det:
            r["detected_only"] = cell_diff(d[d[det].astype(bool)], t, y, cells)
        r["cell"]["p1"] = p1(r["cell"]); r["aipw"]["p1"] = p1(r["aipw"]); out[lg] = r
    return out


def main():
    S = pd.read_parquet(os.path.join(PROC, "switches.parquet")); L = pd.read_parquet(os.path.join(PROC, "longballs.parquet"))
    for D in (S, L):
        for c in ("pre_box", "box10", "box15", "shot10", "shot15", "retained", "first_touch_own"):
            if c in D:
                D[c] = D[c].astype(float)
        D["pressure"] = D.pressure.fillna("none"); D["def_phase"] = D.def_phase.fillna("na"); D["game_state"] = D.game_state.fillna("na")
    S = S[S.x_rec > 0].copy(); S["zone"] = pd.cut(S.x_rec, [0, 17.5, 35, 60], labels=False); S["absy"] = S.y_rec.abs()
    S["runner"] = S.runs_behind >= 1; S["lap"] = S.runs_lap >= 1
    fs = ["x_rec", "absy", "space_rec", "n_def_ahead", "lateral", "flight", "def_phase", "game_state", "kind", "side_time", "mates_far_ahead"]
    cells = ["zone", "def_phase", "kind"]; R = {"n_switches_opp_half": {lg: int((S.comp == lg).sum()) for lg in LEAGUES}}; tests = {}
    for y in ("box10", "shot10"):
        tests["D1_runner_" + y] = battery(S, "runner", y, cells, fs + ["rx_v_fwd"], det="rec_det")
        tests["D2_lap_" + y] = battery(S, "lap", y, cells, fs + ["rx_v_fwd"], det="rec_det")
        mv = S[(S.rx_v_fwd >= 2) | (S.rx_v_fwd < 0.5)].assign(moving=lambda d: d.rx_v_fwd >= 2)
        tests["D3_moving_" + y] = battery(mv, "moving", y, cells, fs + ["runs_behind", "runs_lap"], det="rec_det")
        sp = S[(S.space_rec >= 10) | (S.space_rec < 7)].assign(spacious=lambda d: d.space_rec >= 10)
        tests["D4_space_" + y] = battery(sp, "spacious", y, cells, [f for f in fs if f != "space_rec"] + ["rx_v_fwd", "runs_behind"], det="rec_det")
        rc = S[(S.recovery >= 4) | (S.recovery <= 2)].assign(slow_close=lambda d: d.recovery >= 4)
        tests["D4_recovery_" + y] = battery(rc, "slow_close", y, cells, fs + ["rx_v_fwd", "runs_behind"], det="rec_det")
        mvt = (S.runner | S.lap) & (S.rx_v_fwd >= 2); sta = (S.runs_far == 0) & (S.rx_v_fwd < 0.5)
        ms = S[mvt | sta].assign(movement=mvt[mvt | sta])
        tests["D5_movement_vs_static_" + y] = battery(ms, "movement", y, ["zone", "def_phase"], fs, det="rec_det")
    R["D_usage"] = {lg: dict(runner=float(S[S.comp == lg].runner.mean()), lap=float(S[S.comp == lg].lap.mean()), moving=float((S[S.comp == lg].rx_v_fwd >= 2).mean()),
                             movement=float(((S.runner | S.lap) & (S.rx_v_fwd >= 2))[S.comp == lg].mean()), static=float(((S.runs_far == 0) & (S.rx_v_fwd < 0.5))[S.comp == lg].mean())) for lg in LEAGUES}
    # ---------- E. the nest ----------
    H = L[(~L.set_piece.astype(bool)) & (L.zmax >= 3.0)].copy()
    H["zone"] = pd.cut(H.land_x, [-60, 0, 17.5, 60], labels=False); H["dband"] = pd.cut(H.pass_dist, [0, 36, 44, 200], labels=False); H["dk"] = H.def_kick.clip(0, 2)
    H["nest"] = H.att_already >= 1; H["gx"] = pd.cut(H.land_x, [-60, -20, 0, 15, 30, 60], labels=False); H["gy"] = pd.cut(H.land_y.abs(), [0, 10, 20, 40], labels=False); H["g"] = H.gx.astype(str) + H.gy.astype(str)
    fe = ["x", "y", "land_x", "land_y", "pass_dist", "flight", "zmax", "def_phase", "game_state", "pressure", "team_len", "team_wid", "goal_kick", "def_kick", "tgt_in"]
    ce = ["zone", "def_phase", "dband", "dk"]
    tests["E1_nest_retained"] = battery(H, "nest", "retained", ce, fe)
    tests["E1_nest_box15"] = battery(H, "nest", "box15", ce, fe)
    lost = H[H.first_touch_own == 0]
    tests["E3_nest_second_ball"] = battery(lost, "nest", "retained", ["zone", "dk"], fe)
    E2 = {}
    for lg in LEAGUES:
        d = H[H.comp == lg]
        m = smf.ols("retained ~ att_already + att_arrived + def_already + def_arrived + tgt_in + C(g) + flight + pass_dist + zmax", d).fit(cov_type="cluster", cov_kwds={"groups": d.match_id})
        diff = m.params["att_already"] - m.params["att_arrived"]; V = m.cov_params()
        se = float(np.sqrt(V.loc["att_already", "att_already"] + V.loc["att_arrived", "att_arrived"] - 2 * V.loc["att_already", "att_arrived"]))
        E2[lg] = dict(already=float(m.params["att_already"]), already_se=float(m.bse["att_already"]), arrived=float(m.params["att_arrived"]), arrived_se=float(m.bse["att_arrived"]),
                      def_already=float(m.params["def_already"]), def_arrived=float(m.params["def_arrived"]), diff=float(diff), diff_se=se, p1=float(norm.sf(diff / se)), n=int(len(d)))
    R["E2_already_vs_arrived"] = E2
    R["E4_descriptive"] = {lg: dict(n=int((H.comp == lg).sum()), share_with_nest=float(H[H.comp == lg].nest.mean()), per_team_match=float((H.comp == lg).sum() / (2 * H[H.comp == lg].match_id.nunique())),
                                    att_kick=float(H[H.comp == lg].att_kick.mean()), att_arr=float(H[H.comp == lg].att_arr.mean()), def_kick=float(H[H.comp == lg].def_kick.mean()), def_arr=float(H[H.comp == lg].def_arr.mean()),
                                    retained_by_nest={int(k): [float(v["mean"]), int(v["size"])] for k, v in H[H.comp == lg].groupby(H.att_already.clip(0, 2)).retained.agg(["mean", "size"]).iterrows()},
                                    retained_by_arrivers={int(k): [float(v["mean"]), int(v["size"])] for k, v in H[H.comp == lg].groupby(H.att_arrived.clip(0, 2)).retained.agg(["mean", "size"]).iterrows()},
                                    second_ball_by_nest={int(k): [float(v["mean"]), int(v["size"])] for k, v in lost[lost.comp == lg].groupby(lost.att_already.clip(0, 2)).retained.agg(["mean", "size"]).iterrows()},
                                    first_touch_free_vs_marked=[float(H[(H.comp == lg) & (H.def_kick == 0)].first_touch_own.mean()), float(H[(H.comp == lg) & (H.def_kick >= 1)].first_touch_own.mean())]) for lg in LEAGUES}
    # ---------- verdicts: Holm across the 7 confirmatory tests in WSL ----------
    conf = {"D1": tests["D1_runner_box10"], "D2": tests["D2_lap_box10"], "D3": tests["D3_moving_box10"], "D5": tests["D5_movement_vs_static_box10"], "E1": tests["E1_nest_retained"], "E3": tests["E3_nest_second_ball"]}
    ps = {k: v[CONF]["cell"]["p1"] for k, v in conf.items()}; ps["E2"] = E2[CONF]["p1"]
    order = sorted(ps, key=lambda k: ps[k]); holm = {}; ok = True
    for i, k in enumerate(order):
        ok = ok and ps[k] < 0.05 / (len(order) - i); holm[k] = bool(ok)
    V = {}
    for k, v in conf.items():
        w = v[CONF]; plc = all(not (x["se"] > 0 and x["est"] / x["se"] > 1.645) for x in w["placebo"].values())
        det = ("detected_only" not in w) or np.sign(w["detected_only"]["est"]) == np.sign(w["cell"]["est"])
        V[k] = dict(holm=holm[k], aipw=bool(w["aipw"]["est"] > 0 and w["aipw"]["p1"] < .05), placebo_clean=bool(plc), detected_consistent=bool(det))
        V[k]["confirmed"] = bool(all(V[k].values()))
    V["E2"] = dict(holm=holm["E2"], confirmed=holm["E2"])
    R["tests"] = tests; R["verdicts_WSL"] = V
    for k, v in tests.items():
        print(f"{k:34s} " + " | ".join(f"{lg[:4]} {r['rate_t']:.3f} vs {r['rate_c']:.3f}; cell {r['cell']['est']:+.3f}±{r['cell']['se']:.3f} aipw {r['aipw']['est']:+.3f}±{r['aipw']['se']:.3f} plc {r['placebo']['pre_box']['est']:+.3f} n {r['cell'].get('n_t',0)}/{r['cell'].get('n_c',0)}" for lg, r in v.items()), flush=True)
    print("E2", json.dumps(E2, default=float)); print("E4", json.dumps(R["E4_descriptive"], default=float)); print("usage", R["D_usage"]); print("VERDICTS", json.dumps(V))
    json.dump(R, open(os.path.join(RES, "asi_results_addendum.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
