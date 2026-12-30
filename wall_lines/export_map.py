"""自動の壁を線にまとめ、togikaidrive の course_editor で開ける地図フォルダを書き出す。python wall_lines/export_map.py <コース> [線.json]
線.json を付けると、自動の壁の代わりにその線(draft.json や fit.json)を使う。すき間が残っていても止めず、数を表示する。
出力先は work/<コース>/editor_maps/<コース>_<日時>/。環境変数 GSM_MAP_OUT で変えられる(例: togikaidrive の data/maps/slam_toolbox)。毎回新しいフォルダを作る"""
import json, os, sys, time
import cv2, numpy as np
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
import wall_map as wm

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = (("ok", "confirmed"), ("model", "check_model_only"), ("depth", "check_depth_only"), ("link", "check_linked"))


def rdp(P, e):
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]; d = b - a; L = np.hypot(*d)
    r = np.abs((P[:, 0] - a[0]) * d[1] - (P[:, 1] - a[1]) * d[0]) / L if L > 1e-6 else np.hypot(*(P - a).T); i = r.argmax()
    return np.r_[rdp(P[:i + 1], e)[:-1], rdp(P[i:], e)] if r[i] > e else np.array([a, b])


def lines(P):
    """壁の点 -> 枝分かれで区切った線。10 cm 未満のひげは捨てる"""
    if len(P) < 3:
        return []
    P = np.unique(np.round(P, 3), axis=0); E = cKDTree(P).query_pairs(.045, output_type="ndarray")
    E = E[np.argsort(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1))]; par = list(range(len(P))); G = defaultdict(set)

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in E:
        i, j = root(a), root(b)
        if i != j:
            par[i] = j; G[a].add(b); G[b].add(a)

    def paths():
        seen = set(); o = []
        for s in [i for i in G if len(G[i]) not in (0, 2)]:
            for t in G[s]:
                if (s, t) in seen:
                    continue
                q = [s, t]
                while len(G[q[-1]]) == 2:
                    q.append(next(x for x in G[q[-1]] if x != q[-2]))
                seen |= {(q[0], q[1]), (q[-1], q[-2])}; o.append(q)
        return o
    ln = lambda q: np.linalg.norm(np.diff(P[q], axis=0), axis=1).sum()
    for _ in range(4):
        cut = [q for q in paths() if ln(q) < .10 and (len(G[q[0]]) == 1) != (len(G[q[-1]]) == 1)]
        if not cut:
            break
        for q in cut:
            for a, b in zip(q, q[1:]):
                G[a].discard(b); G[b].discard(a)
    return [rdp(gaussian_filter1d(P[q], 1.5, axis=0, mode="nearest"), .015) for q in paths() if ln(q) > .06]


def auto_walls(w):
    W = [[t, p] for t, k in KINDS for p in lines(np.array(w[k], float).reshape(-1, 2))]
    for i, (t, p) in enumerate(W):               # 種類の境目の小さなすき間を閉じる
        for e in (0, -1):
            c = [(np.linalg.norm(q - p[e], axis=1).min(), j) for j, (_, q) in enumerate(W) if j != i]
            d, j = min(c) if c else (9, 0)
            if .001 < d < .09:
                q = W[j][1]; x = q[np.linalg.norm(q - p[e], axis=1).argmin()]
                p = np.r_[[x], p] if e == 0 else np.r_[p, [x]]; W[i][1] = p
    return [dict(name=f"{t}{i + 1}", kind=t, points=p.round(3).tolist()) for i, (t, p) in enumerate(W)]


def lap(f, M, wp):
    """カメラ0の位置から1周分の走った線を選ぶ。元の場所・同じ向きに戻る区間のうち、長さがふつうで壁から離れているもの"""
    k = f["cam"] == 0; C = (f["C"][k] @ M[:3, :3].T + M[:3, 3])[:, :2]; F = (f["R"][k][:, 2] @ M[:3, :3].T)[:, :2]
    F /= np.linalg.norm(F, axis=1)[:, None]; t = np.linspace(0, 1, 12, endpoint=False)[:, None]; X = []; runs = []
    for i in range(len(C) - 1):                  # 写真の間は、向きに沿ったなめらかな曲線で補う
        d = np.linalg.norm(C[i + 1] - C[i])
        if d > 3. or (d > .1 and (C[i + 1] - C[i]) @ (F[i] + F[i + 1]) < .5 * d):      # 録画の切れ目
            runs.append(X); X = []; continue
        X.append((2 * t**3 - 3 * t**2 + 1) * C[i] + (t**3 - 2 * t**2 + t) * F[i] * d + (3 * t**2 - 2 * t**3) * C[i + 1] + (t**3 - t**2) * F[i + 1] * d)
    L = []
    for X in runs + [X]:
        if not X:
            continue
        X = np.concatenate(X); s = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; s, u = np.unique(s, return_index=True); X = X[u]
        q = np.arange(0, s[-1], .05); Y = np.c_[np.interp(q, s, X[:, 0]), np.interp(q, s, X[:, 1])]
        if len(Y) < 140:
            continue
        Y = gaussian_filter1d(Y, 4, axis=0); h = np.gradient(Y, axis=0); h /= np.linalg.norm(h, axis=1)[:, None] + 1e-9
        for i in range(0, len(Y) - 130, 5):
            J = np.arange(i + 120, min(len(Y), i + 1200)); c = J[(np.linalg.norm(Y[J] - Y[i], axis=1) < .2) & (h[J] @ h[i] > .93)]
            if len(c):
                L.append(Y[i:c[0]])
    if not L:
        return np.zeros((0, 2))
    ln = np.array([len(l) * .05 for l in L]); n, e = np.histogram(ln, np.arange(5, 62, 1)); m = e[n.argmax()] + .5
    T = cKDTree(wp).query; C = [l for l, a in zip(L, ln) if abs(a - m) < 1.5] or L
    r = max(C, key=lambda l: np.minimum(T(l)[0], .45).mean() + 2 * min(np.percentile(T(l)[0], 1), .25))
    k = len(r); r = r + np.outer(np.arange(k) / k, r[0] - r[-1])      # 始点と終点を合わせる
    r = gaussian_filter1d(r, 4, axis=0, mode="wrap")
    return wm.dens(r, .2, True)


def move_ply(src, dst, T):
    """3DGS の ply を地図の座標へ移す(向き・大きさ・球面調和の色も)"""
    b = open(src, "rb").read(); h = b.index(b"end_header") + 11; hd = [l.split() for l in b[:h].decode().split("\n")]
    names = [l[2] for l in hd if l[:1] == ["property"]]; N = int([l[2] for l in hd if l[:1] == ["element"]][0])
    V = np.frombuffer(b, "<f4", N * len(names), h).reshape(N, -1).astype("f8").copy(); ix = {k: i for i, k in enumerate(names)}
    S = np.cbrt(np.linalg.det(T[:3, :3])); R = T[:3, :3] / S; assert np.abs(R @ R.T - np.eye(3)).max() < 1e-4
    V[:, :3] = V[:, :3] @ T[:3, :3].T + T[:3, 3]; V[:, [ix[f"scale_{i}"] for i in range(3)]] += np.log(S)
    qi = [ix[f"rot_{i}"] for i in range(4)]; Q = V[:, qi]; V[:, qi] = (Ro.from_matrix(R) * Ro.from_quat(Q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]

    def Y(d):
        x, y, z = d.T
        return [np.c_[-.4886025 * y, .4886025 * z, -.4886025 * x],
                np.c_[1.0925485 * x * y, -1.0925485 * y * z, .3153916 * (3 * z**2 - 1), -1.0925485 * x * z, .5462742 * (x * x - y * y)],
                np.c_[-.5900436 * y * (3 * x * x - y * y), 2.8906114 * x * y * z, -.4570458 * y * (5 * z**2 - 1), .3731764 * z * (5 * z**2 - 3),
                      -.4570458 * x * (5 * z**2 - 1), 1.4453057 * z * (x * x - y * y), -.5900436 * x * (x * x - 3 * y * y)]]
    d = np.random.default_rng(0).normal(size=(400, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; nr = sum(k.startswith("f_rest_") for k in names) // 3; o = 0
    for l, (a, c) in enumerate(zip(Y(d), Y(d @ R))):
        if o >= nr:
            break
        A = np.linalg.lstsq(a, c, rcond=None)[0]; assert np.abs(a @ A - c).max() < 1e-3; k = 2 * l + 3
        for ch in range(3):
            j = [ix[f"f_rest_{ch * nr + o + i}"] for i in range(k)]; V[:, j] = V[:, j] @ A.T
        o += k
    os.makedirs(os.path.dirname(dst), exist_ok=True); open(dst, "wb").write(b[:h] + V.astype("<f4").tobytes())


def main():
    n = sys.argv[1]; W = f"{H}/work/{n}/"; w = json.load(open(W + "walls.json", encoding="utf8")); M = np.array(w["map_from_model"]); f = np.load(W + "poses_all.npz", allow_pickle=True)
    walls = json.load(open(sys.argv[2], encoding="utf8"))["walls"] if len(sys.argv) > 2 else auto_walls(w); walls = wm.usable(walls)
    assert walls, "壁の線が1本もありません"
    route = lap(f, M, np.concatenate([wm.dens(q["points"]) for q in walls])).round(3)
    stem = f"{n}_{time.strftime('%Y%m%d_%H%M%S')}"; out = f"{os.environ.get('GSM_MAP_OUT') or W + 'editor_maps'}/{stem}"; os.makedirs(out)
    im, lo = wm.raster(walls, route); ok, png = cv2.imencode(".png", im); png = png.tobytes(); open(f"{out}/{n}_map.png", "wb").write(png)
    open(f"{out}/{n}_map.yaml", "w", encoding="utf8").write(wm.yaml_text(f"{n}_map.png", lo))
    c = wm.centerline(walls, route)
    if c:
        open(f"{out}/{n}_centerline.csv", "w", encoding="utf8").write("# x_m,y_m,w_tr_right_m,w_tr_left_m\n" + "".join("%.4f,%.4f,%.3f,%.3f\n" % tuple(q) for q in c))
        g = wm.dens(route, .6, True)             # 画面で動かす点(間隔を広めにする)
        open(f"{out}/{n}_centerline_wp.csv", "w", encoding="utf8").write("# control waypoints for course_editor  loop=1\n# x_m,y_m\n" + "".join("%.4f,%.4f\n" % tuple(q) for q in g))
    src = dict(source="gs-minicar", frame="Z up, metres. map x,y = 3D x,y", floor=dict(a=0., b=0., c=0.), walls=f"{n}_walls.json", localization_backend="als", has_posegraph=False)
    hi = lo + np.array(im.shape[::-1]) * wm.RES
    src["excludes"] = [[round(float(v), 3) for v in (*(lo - 1), *(hi + 1))]]      # 地図全体。3Dの粒が壁として足され、消した壁が戻るのを止める
    if os.path.exists(W + "model.ply"):
        move_ply(W + "model.ply", f"{out}/3d/{n}.ply", M); src["ply"] = f"3d/{n}.ply"
    if os.path.exists(W + "lines/bev.png"):      # 真上から見た写真の絵。写っていない所は透明にする
        b = cv2.imread(W + "lines/bev.png"); x0, y0, x1, y1 = json.load(open(W + "lines/bounds.json")); h_, w_ = b.shape[:2]
        cv2.imwrite(f"{out}/{n}_backdrop.png", np.dstack([b, np.where(b.any(2), 255, 0).astype("u1")]))
        src["backdrop"] = dict(image=f"{n}_backdrop.png", bounds=[x0, y1 - h_ / 100, x0 + w_ / 100, y1])
    cf = f"{H}/courses/{n}.json"; unit = json.load(open(cf, encoding="utf8")).get("unit_m") if os.path.exists(cf) else w.get("unit")
    src["gs_minicar"] = dict(course=n, unit_m=unit, map_from_model=M.tolist(), scale=1.0)
    json.dump(src, open(f"{out}/map_source.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    import hashlib
    json.dump(dict(walls=walls, route=route.tolist(), map_sha=hashlib.sha256(png).hexdigest()), open(f"{out}/{n}_walls.json", "w", encoding="utf8"), ensure_ascii=False)
    r = wm.check(walls, route); num = lambda k: sum(p["kind"] == k for p in r["problems"])
    print(f"壁の線 {r['count']} 本 {r['length']} m、走った線 1周 {len(route) * .2:.1f} m" if len(route) else f"壁の線 {r['count']} 本 {r['length']} m、1周分の走った線は見つからず")
    print(f"直す候補: 外へ抜けるすき間 {num('gap')}{'' if r['leak_list_complete'] else ' 以上'}、走った線が壁を通る {num('cross')}、近すぎる {num('near')}、つながっていない端 {num('end')}")
    print("course_editor 用の地図:", os.path.relpath(out, H) if out.startswith(H) else out)


if __name__ == "__main__":
    main()
