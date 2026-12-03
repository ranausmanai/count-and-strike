"""ASI 2027: build analysis tables from SkillCorner tracking + dynamic events (PREREGISTRATION_ASI.md).
Per match -> rows for: switches (direct and relayed), side-spell possessions with far-side options, long balls, block lag.
All coordinates are normalised so the team in possession attacks toward +x. Output: data/skillcorner/proc/*.parquet (never committed)."""
import gzip, json, os, sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import sc

MATCHES = os.path.join(sc.DATA, "matches"); PROC = os.path.join(sc.DATA, "proc")
SIDE = 9.0        # |y| >= 9 m counts as "on a side"
LAT = 25.0        # lateral metres for a switch
HZ = 10


class Match:
    def __init__(self, mid):
        d = os.path.join(MATCHES, str(mid)); self.mid = mid
        self.meta = json.load(open(os.path.join(d, "match.json")))
        z = np.load(os.path.join(d, "tracking.npz"))
        self.frame = z["frame"]; self.xy = z["xy"]; self.det = z["det"]; self.ball = z["ball"]; self.ball_det = z["ball_det"]
        self.poss_group = z["poss_group"]; self.pids = z["player_ids"]
        self.col = {int(p): i for i, p in enumerate(self.pids)}
        home = self.meta["home_team"]["id"]; self.home = home; self.away = self.meta["away_team"]["id"]
        team = {}; gk = set()
        for p in self.meta["players"]:
            team[p["id"]] = p["team_id"]
            if (p.get("player_role") or {}).get("acronym") == "GK":
                gk.add(p["id"])
        self.team_of = team
        self.is_home = np.array([team.get(int(p)) == home for p in self.pids]); self.is_gk = np.array([int(p) in gk for p in self.pids])
        self.ev = pd.read_csv(gzip.open(os.path.join(d, "events.csv.gz")), low_memory=False)

    def row(self, f):
        i = int(np.searchsorted(self.frame, f))
        return min(i, len(self.frame) - 1)

    def players(self, f, team_id, sign, outfield=True):
        """Positions (normalised) and detection flags of one team's players at frame f."""
        i = self.row(f); m = self.is_home if team_id == self.home else ~self.is_home
        if outfield:
            m = m & ~self.is_gk
        p = self.xy[i, m] * sign; ok = ~np.isnan(p[:, 0])
        return p[ok], self.det[i, m][ok], self.pids[m][ok]

    def pos(self, f, pid, sign):
        j = self.col.get(int(pid))
        if j is None:
            return None, False
        i = self.row(f); p = self.xy[i, j]
        if np.isnan(p[0]):
            return None, False
        return p * sign, bool(self.det[i, j])

    def opp(self, team_id):
        return self.away if team_id == self.home else self.home


def nearest(p, others):
    if p is None or len(others) == 0:
        return np.nan, -1
    d = np.hypot(others[:, 0] - p[0], others[:, 1] - p[1]); j = int(np.argmin(d))
    return float(d[j]), j


def outcomes(pp, team, f0, horizon):
    """Box entry / shot / best xThreat for `team` in (f0, f0 + horizon]."""
    w = pp[(pp.team_id == team) & (pp.frame_start > f0) & (pp.frame_start <= f0 + horizon)]
    box = bool((w.penalty_area_start.astype(bool) | w.penalty_area_end.astype(bool)).any()) if len(w) else False
    shot = bool((w.end_type == "shot").any()) if len(w) else False
    xt = float(np.nanmax(w.player_targeted_xthreat.values)) if len(w) and w.player_targeted_xthreat.notna().any() else 0.0
    return box, shot, xt


def pre(pp, team, f0, horizon=100):
    w = pp[(pp.team_id == team) & (pp.frame_start >= f0 - horizon) & (pp.frame_start < f0)]
    box = bool((w.penalty_area_start.astype(bool) | w.penalty_area_end.astype(bool)).any()) if len(w) else False
    xt = float(np.nanmax(w.player_targeted_xthreat.values)) if len(w) and w.player_targeted_xthreat.notna().any() else 0.0
    return box, xt


def side_time(M, f_rel, sign, y_side, chain_start):
    """Seconds the ball has continuously been on the release side (|y| >= SIDE), back from release, within the team's possession chain."""
    i1 = M.row(f_rel); i0 = M.row(max(chain_start, f_rel - 150))
    by = M.ball[i0:i1 + 1, 1] * sign
    ok = (by * np.sign(y_side) >= SIDE) | np.isnan(by)
    bad = np.where(~ok)[0]
    start = (bad[-1] + 1) if len(bad) else 0
    return max(0.0, (len(by) - 1 - start) / HZ)


def process(mid):
    try:
        M = Match(mid)
    except Exception as e:
        return None
    ev = M.ev; comp = M.meta["competition_edition"]["competition"]["name"]
    pp = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    pp["sign"] = np.where(pp.attacking_side == "left_to_right", 1.0, -1.0)
    for c in ("x_start", "y_start", "x_end", "y_end", "player_targeted_x_reception", "player_targeted_y_reception"):
        pp[c + "_n"] = pp[c]  # event coordinates are already in the possessing team's attacking frame; tracking is not
    # possession chains: consecutive player possessions by the same team
    chain = (pp.team_id != pp.team_id.shift()).cumsum(); pp["chain_start"] = pp.groupby(chain).frame_start.transform("min")
    runs = ev[ev.event_type == "off_ball_run"][["team_id", "frame_start", "frame_end", "event_subtype", "x_start", "y_start", "x_end", "y_end", "player_id"]]
    po = ev[ev.event_type == "passing_option"]
    po_by = {k: g for k, g in po.groupby("associated_player_possession_event_id")}
    base = dict(match_id=mid, comp=comp)
    hs, as_ = M.meta["home_team_score"], M.meta["away_team_score"]
    switches, spells, longs = [], [], []
    n = len(pp)
    nxt_same = {}  # index of the reception event for a successful pass
    for i in range(n):
        r = pp.iloc[i]
        if r.end_type != "pass":
            continue
        team = r.team_id; s = r.sign; f_rel = int(r.frame_end); opp = M.opp(team)
        ctx = dict(base, team_id=team, opp_id=opp, period=r.period, frame=f_rel, x=r.x_end_n, y=r.y_end_n, third=r.third_end,
                   def_phase=r.team_out_of_possession_phase_type, att_phase=r.team_in_possession_phase_type, game_state=r.game_state,
                   pressure=r.get("overall_pressure_end"), organised=r.organised_defense, n_options=r.n_passing_options,
                   passer_sep=r.separation_end, set_piece=isinstance(r.game_interruption_before, str))
        # the next possession event (any team) = first touch after the pass
        j = i + 1
        nx = pp.iloc[j] if j < n else None
        ok_pass = r.pass_outcome == "successful" and nx is not None and nx.team_id == team and nx.player_id == r.player_targeted_id and nx.frame_start - f_rel <= 80
        yr = r.player_targeted_y_reception_n; xr = r.player_targeted_x_reception_n
        st = side_time(M, f_rel, s, r.y_end_n, int(r.chain_start)) if abs(r.y_end_n) >= SIDE else 0.0
        is_switch = (abs(r.y_end_n) >= SIDE and pd.notna(yr) and abs(yr) >= SIDE and np.sign(yr) != np.sign(r.y_end_n) and abs(yr - r.y_end_n) >= LAT)

        def reception_block(first, last_rx, kind, n_pass):
            """Features of a switch that started at event `first` (release) and was received by event `last_rx`."""
            f0 = int(first.frame_end); f1 = int(last_rx.frame_start); rid = last_rx.player_id
            p0, d0 = M.pos(f0, rid, s); p1, d1 = M.pos(f1, rid, s)
            D0, Dd0, _ = M.players(f0, opp, s); D1, Dd1, _ = M.players(f1, opp, s)
            sp0, j0 = nearest(p0, D0); sp1, j1 = nearest(p1, D1)
            # recovery: time until the nearest defender is within 3 m of the receiver (cap 8 s)
            rec_t = 8.0
            for k in range(0, 81, 2):
                pk, _ = M.pos(f1 + k, rid, s); Dk, _, _ = M.players(f1 + k, opp, s)
                dk, _ = nearest(pk, Dk)
                if dk == dk and dk <= 3.0:
                    rec_t = k / HZ; break
            dur = (int(last_rx.frame_end) - f1) / HZ
            fwd_pass = last_rx.end_type == "pass" and last_rx.pass_direction == "forward"
            fwd_carry = (last_rx.x_end_n - last_rx.x_start_n) >= 5.0
            # time of the first forward action: a forward pass happens at the end of the possession; a carry is under way from the start
            t_fwd = (0.0 if fwd_carry else dur) if (fwd_pass or fwd_carry) else np.nan
            box, shot, xt = outcomes(pp, team, f1, 100); pbox, pxt = pre(pp, team, f0)
            st0 = side_time(M, f0, s, first.y_end_n, int(first.chain_start))
            # teammates' off-ball runs under way when the ball arrives (started before reception + 0.5 s, still going at reception)
            rr = runs[(runs.team_id == team) & (runs.frame_start <= f1 + 5) & (runs.frame_end >= f1) & (runs.player_id != rid)]
            same = rr[np.sign(rr.y_end) == np.sign(last_rx.y_start_n)]
            ahead = lambda d, kinds: int(d.event_subtype.isin(kinds).sum())
            # receiver's own movement in the 0.5 s before the ball arrives (m/s toward goal)
            pm, _ = M.pos(f1 - 5, rid, s); v_fwd = float((p1[0] - pm[0]) / 0.5) if (p1 is not None and pm is not None) else np.nan
            A1_, _, _ = M.players(f1, team, s)
            far_side = np.sign(A1_[:, 1]) == np.sign(last_rx.y_start_n) if len(A1_) else np.array([])
            rx_opt = po_by.get(last_rx.event_id)
            c0 = dict(ctx); c0.update(frame=f0, x=first.x_end_n, y=first.y_end_n, third=first.third_end, def_phase=first.team_out_of_possession_phase_type,
                                      pressure=first.get("overall_pressure_end"), organised=first.organised_defense, passer_sep=first.separation_end)
            return dict(c0, kind=kind, n_pass=n_pass, side_time=st0, flight=(f1 - f0) / HZ, lateral=abs(last_rx.y_start_n - first.y_end_n),
                        dist=float(np.hypot(last_rx.x_start_n - first.x_end_n, last_rx.y_start_n - first.y_end_n)), x_rec=last_rx.x_start_n, y_rec=last_rx.y_start_n,
                        high=bool(first.high_pass) if pd.notna(first.high_pass) else False, space_rel=sp0, space_rec=sp1,
                        rec_det=bool(d1), def_det=bool(Dd1[j1]) if j1 >= 0 else False, recovery=rec_t, rx_dur=dur, fwd_pass=bool(fwd_pass), fwd_carry=bool(fwd_carry),
                        t_fwd=t_fwd, rx_one_touch=bool(last_rx.one_touch), box10=box, shot10=shot, xt10=xt, lead_to_shot=bool(last_rx.lead_to_shot),
                        pre_box=pbox, pre_xt=pxt, rx_sep=last_rx.separation_start,
                        runs_any=len(rr), runs_far=len(same), runs_behind=ahead(same, ["behind", "run_ahead_of_the_ball", "cross_receiver"]), runs_lap=ahead(same, ["overlap", "underlap"]),
                        runs_support=ahead(same, ["support", "coming_short", "dropping_off"]), rx_v_fwd=v_fwd, mates_far=int(far_side.sum()) if len(A1_) else 0,
                        mates_far_ahead=int((far_side & (A1_[:, 0] > p1[0])).sum()) if (len(A1_) and p1 is not None) else 0,
                        rx_n_options=float(len(rx_opt)) if rx_opt is not None else 0.0, rx_best_xt=float(rx_opt.xthreat.max()) if rx_opt is not None and len(rx_opt) else 0.0, n_def_ahead=float(np.sum(D1[:, 0] > p1[0])) if p1 is not None else np.nan)

        if is_switch and ok_pass and r.third_end != "defensive_third":
            switches.append(reception_block(r, nx, "direct", 1))
        # relayed switch: this successful pass is NOT a switch but completes a side change begun 1-2 passes earlier, within 6 s
        if (not is_switch) and ok_pass and pd.notna(yr) and abs(nx.y_start_n) >= SIDE:
            for back in (1, 2):
                k = i - back
                if k < 0:
                    break
                a = pp.iloc[k]
                if a.team_id != team or a.end_type != "pass" or a.pass_outcome != "successful" or int(a.frame_end) < f_rel - 60:
                    break
                ya = a.y_end_n
                if abs(ya) >= SIDE and np.sign(ya) != np.sign(nx.y_start_n) and abs(nx.y_start_n - ya) >= LAT and a.third_end != "defensive_third":
                    single = pd.notna(a.player_targeted_y_reception_n) and abs(a.player_targeted_y_reception_n - a.y_end_n) >= LAT
                    if not single:
                        switches.append(reception_block(a, nx, "relayed", back + 1))
                    break
        # A6: side-spell possession with a far-side option at the pass moment
        if abs(r.y_end_n) >= SIDE and st >= 3.0 and r.third_end != "defensive_third" and not ctx["set_piece"]:
            g = po_by.get(r.event_id)
            if g is not None and len(g):
                g = g[g.passing_option_at_pass_moment.astype(bool)]
                oy = g.y_end.values; ox = g.x_end.values
                far = (np.sign(oy) != np.sign(r.y_end_n)) & (np.abs(oy) >= SIDE) & (np.abs(oy - r.y_end_n) >= LAT)
                okc = far & (g.xpass_completion.values >= 0.6)
                box, shot, xt = outcomes(pp, team, f_rel, 150); pbox, pxt = pre(pp, team, f_rel)
                spells.append(dict(ctx, side_time=st, far_any=bool(far.any()), far_ok=bool(okc.any()), far_best_xpass=float(g.xpass_completion.values[far].max()) if far.any() else np.nan,
                                   far_best_xt=float(g.xthreat.values[far].max()) if far.any() else np.nan, took_switch=bool(is_switch), pass_ok=r.pass_outcome == "successful",
                                   box15=box, shot15=shot, xt15=xt, pre_box=pbox, pre_xt=pxt, best_other_xt=float(g.xthreat.values[~far].max()) if (~far).any() else 0.0))
        # long balls
        # Long balls are defined from geometry, not from the event's pass_distance/high_pass (those exist only for successful passes).
        land = np.array([nx.x_start, nx.y_start]) * (1.0 if nx.team_id == team else -1.0) if nx is not None else None
        ldist = float(np.hypot(land[0] - r.x_end_n, land[1] - r.y_end_n)) if land is not None else 0.0
        if (ldist >= 30 and nx.period == r.period and 5 <= nx.frame_start - f_rel <= 80 and not isinstance(nx.game_interruption_before, str)):
            f1 = int(nx.frame_start)
            zz = M.ball[M.row(f_rel):M.row(f1) + 1, 2]; zmax = float(np.nanmax(zz)) if np.isfinite(zz).any() else np.nan
            A0, _, ida0 = M.players(f_rel, team, s); A1, Ad1, ida1 = M.players(f1, team, s); D0, _, idd0 = M.players(f_rel, opp, s); D1, Dd1, idd1 = M.players(f1, opp, s)
            within = lambda P: np.hypot(P[:, 0] - land[0], P[:, 1] - land[1]) <= 10.0
            a0 = set(ida0[within(A0)].tolist()); a1m = within(A1); a1 = set(ida1[a1m].tolist()); d0 = set(idd0[within(D0)].tolist()); d1m = within(D1); d1 = set(idd1[d1m].tolist())
            tgt = int(r.player_targeted_id) if pd.notna(r.player_targeted_id) else -1
            later = pp[(pp.frame_start <= f1 + 50)]
            last = later.iloc[-1]
            retained = bool(last.team_id == team)
            box, shot, xt = outcomes(pp, team, f1, 150)
            pbox, pxt = pre(pp, team, f_rel)
            longs.append(dict(ctx, flight=(f1 - f_rel) / HZ, pass_dist=ldist, zmax=zmax, pass_ok=r.pass_outcome == "successful", ev_high=r.high_pass is True, land_x=land[0], land_y=land[1], att_kick=len(a0), att_arr=len(a1), def_kick=len(d0), def_arr=len(d1),
                              att_already=len(a1 & a0 - {tgt}), att_arrived=len(a1 - a0 - {tgt}), tgt_in=int(tgt in a1), def_already=len(d1 & d0), def_arrived=len(d1 - d0),
                              det_share=float(np.concatenate([Ad1[a1m], Dd1[d1m]]).mean()) if (a1m.sum() + d1m.sum()) else np.nan,
                              first_touch_own=bool(nx.team_id == team), retained=retained, box15=box, shot15=shot, xt15=xt, pre_box=pbox, pre_xt=pxt,
                              team_len=float(np.ptp(A0[:, 0])) if len(A0) else np.nan, team_wid=float(np.ptp(A0[:, 1])) if len(A0) else np.nan,
                              goal_kick=r.start_type == "goal_kick_reception" or r.game_interruption_before == "goal_kick_for"))
    # block lag per defending team
    lags = []
    for team in (M.home, M.away):
        g = 2 if team == M.home else 1  # opponent in possession
        m = (M.is_home if team == M.home else ~M.is_home) & ~M.is_gk
        cy = np.nanmean(M.xy[:, m, 1], axis=1); by = M.ball[:, 1]
        valid = (M.poss_group == g) & M.ball_det & ~np.isnan(cy) & ~np.isnan(by)
        if valid.sum() < 3000:
            continue
        b = np.polyfit(by[valid], cy[valid], 1)[0]
        best = (-1, 0); cors = []
        vb = by[10:] - by[:-10]; vc = cy[10:] - cy[:-10]; vv = valid[10:] & valid[:-10]
        for L in range(0, 41, 2):
            a_ = vb[:len(vb) - L]; c_ = vc[L:]; k = vv[:len(vv) - L] & vv[L:]
            if k.sum() < 2000:
                cors.append(np.nan); continue
            cc = float(np.corrcoef(a_[k], c_[k])[0, 1]); cors.append(cc)
            if cc > best[0]:
                best = (cc, L)
        lags.append(dict(base, team_id=team, slope=float(b), lag_s=best[1] / HZ, peak_corr=best[0], n=int(valid.sum())))
    res = dict(base, home=M.home, away=M.away, hs=hs, as_=as_, date=M.meta["date_time"])
    return pd.DataFrame(switches), pd.DataFrame(spells), pd.DataFrame(longs), pd.DataFrame(lags), res


def main():
    os.makedirs(PROC, exist_ok=True)
    mids = sorted(int(d) for d in os.listdir(MATCHES) if os.path.exists(os.path.join(MATCHES, d, "tracking.npz")) and os.path.exists(os.path.join(MATCHES, d, "events.csv.gz")))
    if len(sys.argv) > 1:
        mids = mids[:int(sys.argv[1])]
    out = [[], [], [], [], []]
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(process, mids, chunksize=2):
            if r is None:
                continue
            for k in range(4):
                if len(r[k]):
                    out[k].append(r[k])
            out[4].append(r[4])
    for name, L in zip(("switches", "spells", "longballs", "lags"), out[:4]):
        D = pd.concat(L, ignore_index=True); D.to_parquet(os.path.join(PROC, name + ".parquet")); print(name, D.shape, D.groupby("comp").size().to_dict())
    pd.DataFrame(out[4]).to_parquet(os.path.join(PROC, "matches.parquet")); print("matches", len(out[4]))


if __name__ == "__main__":
    main()
