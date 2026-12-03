"""Download every licensed match (meta, dynamic events, tracking) and store tracking compactly.
Raw tracking (~90 MB JSONL per match) is converted to a compressed .npz (~10 MB) and deleted. Resumable.
usage: python fetch.py [n_threads]"""
import gzip, json, os, shutil, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import sc

OUT = os.path.join(sc.DATA, "matches"); os.makedirs(OUT, exist_ok=True)


def compact(jsonl, dest):
    frames, period, ts, ball, bdet, poss_p, poss_g, rows = [], [], [], [], [], [], [], []
    ids = {}
    with open(jsonl) as f:
        for line in f:
            d = json.loads(line)
            if d.get("period") is None:
                continue
            frames.append(d["frame"]); period.append(d["period"])
            h, m, s = d["timestamp"].split(":"); ts.append(int(h) * 3600 + int(m) * 60 + float(s))
            b = d.get("ball_data") or {}
            ball.append((b.get("x"), b.get("y"), b.get("z"))); bdet.append(bool(b.get("is_detected")))
            p = d.get("possession") or {}
            poss_p.append(p.get("player_id") or -1); poss_g.append({"home team": 1, "away team": 2}.get(p.get("group"), 0))
            r = []
            for q in d.get("player_data") or []:
                j = ids.setdefault(q["player_id"], len(ids)); r.append((j, q["x"], q["y"], bool(q.get("is_detected"))))
            rows.append(r)
    n, k = len(frames), len(ids)
    xy = np.full((n, k, 2), np.nan, np.float32); det = np.zeros((n, k), bool)
    for i, r in enumerate(rows):
        for j, x, y, dd in r:
            xy[i, j, 0] = x; xy[i, j, 1] = y; det[i, j] = dd
    np.savez_compressed(dest, frame=np.array(frames, np.int32), period=np.array(period, np.int8), t=np.array(ts, np.float32),
                        ball=np.array(ball, np.float32), ball_det=np.array(bdet), poss_player=np.array(poss_p, np.int32),
                        poss_group=np.array(poss_g, np.int8), xy=xy, det=det, player_ids=np.array(list(ids), np.int32))


def one(m):
    mid = m["id"]; d = os.path.join(OUT, str(mid)); os.makedirs(d, exist_ok=True)
    try:
        if not os.path.exists(os.path.join(d, "match.json")):
            json.dump(sc.get(f"match/{mid}/").json(), open(os.path.join(d, "match.json"), "w"))
        if not os.path.exists(os.path.join(d, "events.csv.gz")):
            raw = os.path.join(d, "events.csv"); sc.download(f"match/{mid}/dynamic_events/", raw, {"file_format": "csv"})
            with open(raw, "rb") as a, gzip.open(raw + ".gz", "wb") as b:
                shutil.copyfileobj(a, b)
            os.remove(raw)
        if not os.path.exists(os.path.join(d, "tracking.npz")):
            raw = os.path.join(d, "tracking.jsonl"); sc.download(f"match/{mid}/tracking/", raw, {"data_version": 3})
            compact(raw, os.path.join(d, "tracking_tmp.npz")); os.replace(os.path.join(d, "tracking_tmp.npz"), os.path.join(d, "tracking.npz")); os.remove(raw)
        return mid, "ok"
    except Exception as e:
        return mid, f"ERR {e}"


def main():
    ms = []; path = "matches/"; params = {"user": "true", "limit": 100, "offset": 0}
    while True:
        j = sc.get(path, params).json(); ms += j["results"]
        if not j.get("next"):
            break
        params["offset"] += 100
    json.dump(ms, open(os.path.join(sc.DATA, "matches.json"), "w"))
    ms = [m for m in ms if m.get("status") == "closed"]
    print("matches", len(ms), flush=True); t0 = time.time(); done = 0
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for mid, st in ex.map(one, ms):
            done += 1; print(done, mid, st, round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
