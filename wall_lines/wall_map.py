"""壁の線 -> 2D地図と点検。gs-minicar の wall_lines/wall_map.py と togikaidrive の localization/wall_map.py は同じ内容にしておく。
線は [{"name": 名前, "points": [[x, y], ...], ...}]、単位は m。route は走った線の1周分(無ければ空)。地図の配列は行0が y の小さい側。"""
import math
from collections import deque

import cv2
import numpy as np
from scipy.spatial import cKDTree

RES = .05          # 地図の1画素 [m]
SUB = 10           # 線を引く時の細かさ(1画素をこの数に分ける)
WALL, FREE, UNKNOWN = 0, 254, 205
CAR = .10          # 走った線から壁までがこれより近い所は「近すぎる」
JOIN = .35         # 線の端から別の線までがこれより近くて、つながっていなければ印を付ける


def dens(P, step=.02, closed=False):
    """線を step ごとの点にする"""
    P = np.asarray(P, float).reshape(-1, 2)
    if closed and len(P):
        P = np.r_[P, P[:1]]
    if len(P) < 2:
        return P
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    t = t[:-1] if closed else t
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]


def usable(walls):
    return [w for w in walls if len(w.get("points") or []) > 1]


def frame(walls, route, res=RES, margin=.5):
    """地図の左下の座標と大きさ(画素)"""
    A = np.concatenate([np.asarray(w["points"], float).reshape(-1, 2) for w in walls] + [np.asarray(route, float).reshape(-1, 2)])
    lo = np.floor((A.min(0) - margin) / res) * res
    return lo, np.ceil((A.max(0) + margin - lo) / res).astype(int)


def draw(walls, lo, wh, res=RES):
    """線が通る画素を True にする"""
    L = np.zeros((wh[1] * SUB, wh[0] * SUB), "u1")
    for w in walls:
        q = np.round((np.asarray(w["points"], float) - lo) / (res / SUB) - .5).astype(np.int32)
        cv2.polylines(L, [q.reshape(-1, 1, 2)], False, 1, 2)
    return L.reshape(wh[1], SUB, wh[0], SUB).max((1, 3)) > 0


def _cell(p, lo, res, shape):
    c = np.floor((np.asarray(p, float) - lo) / res).astype(int)
    return np.clip(c, 0, [shape[1] - 1, shape[0] - 1])


def region(W, route, lo, res=RES):
    """走った線から壁を越えずに行ける所"""
    c = _cell(route, lo, res, W.shape)
    _, lab = cv2.connectedComponents((~W).astype("u1"), connectivity=4)
    ids = np.unique(lab[c[:, 1], c[:, 0]])
    return np.isin(lab, ids[ids > 0])


def _outside(F):
    return bool(F[0].any() or F[-1].any() or F[:, 0].any() or F[:, -1].any())


def gaps(W, route, lo, wp, res=RES, limit=25):
    """外へ抜けるすき間を1つずつ見つけ、仮にふさいで次を探す。
    戻り値: (すき間の一覧, ふさいだ壁, 全部ふさげたか)"""
    W = W.copy(); out = []
    RT, T = cKDTree(route), cKDTree(wp)
    hh, ww = W.shape
    for _ in range(limit):
        if not _outside(region(W, route, lo, res)):
            return out, W, True
        par = -np.ones(hh * ww, int); q = deque(); end = None
        for x, y in {tuple(k) for k in _cell(route, lo, res, W.shape).tolist()}:
            if not W[y, x]:
                par[y * ww + x] = -2; q.append((x, y))
        while q:
            x, y = q.popleft()
            if x in (0, ww - 1) or y in (0, hh - 1):
                end = (x, y); break
            for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if not W[b, a] and par[b * ww + a] == -1:
                    par[b * ww + a] = y * ww + x; q.append((a, b))
        if end is None:
            return out, W, True
        P = []; i = end[1] * ww + end[0]
        while i != -2:
            P.append((i % ww, i // ww)); i = par[i]
        P = lo + (np.array(P) + .5) * res
        best = None
        for p, dr in zip(P, RT.query(P)[0]):      # 抜け道の点ごとに、両側の壁を結ぶ一番短い線
            if dr < .12:
                continue
            j = np.array(T.query_ball_point(p, 1.6), int)
            if len(j) < 2 or any(math.hypot(p[0] - o["x"], p[1] - o["y"]) < .03 for o in out):
                continue
            v = wp[j] - p; d = np.hypot(*v.T); u = v / np.maximum(d, 1e-6)[:, None]; a = d.argmin()
            w = v - v[a]; g = np.hypot(*w.T)
            off = np.abs(v[a, 0] * w[:, 1] - v[a, 1] * w[:, 0]) / np.maximum(g, 1e-6)
            m = (u @ u[a] < -.3) & (off < .07)
            if not m.any():
                continue
            b = np.nonzero(m)[0][g[m].argmin()]
            if best is not None and g[b] >= best[2]:
                continue
            if RT.query(dens([wp[j[a]], wp[j[b]]], .03))[0].min() < .12:
                continue
            best = (*p, g[b], wp[j[a]], wp[j[b]])
        if best is None or best[2] > 2.5:
            return out, W, False
        x, y, g, a, b = best
        out.append(dict(x=round(float(x), 3), y=round(float(y), 3), width=round(float(g), 3), a=a.round(3).tolist(), b=b.round(3).tolist()))
        s = dens([a, b], .01)
        for k in (_cell(s, lo, res, W.shape), _cell(s + [res / 2, 0], lo, res, W.shape)):
            W[k[:, 1], k[:, 0]] = True
    return out, W, False


def loose_ends(walls, tol=.02):
    """つながっていない端。すぐ近くに別の線(または自分の離れた所)があるのに届いていないもの"""
    out = []; D = [dens(w["points"]) for w in walls]
    for i, w in enumerate(walls):
        P = np.asarray(w["points"], float)
        for e in (0, -1):
            p = P[e]
            best = None
            for j, q in enumerate(D):
                if j == i:                       # 自分自身は、端から 0.5 m より先だけを見る
                    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; s = s if e == 0 else s[-1] - s
                    q = q[s > .5]
                if not len(q):
                    continue
                d = np.hypot(*(q - p).T); k = d.argmin()
                if best is None or d[k] < best[0]:
                    best = (float(d[k]), q[k])
            v = p - P[1 if e == 0 else -2]       # 線の伸びる向き。横に並ぶ線(板の表と裏)は数えない
            if best is not None and tol < best[0] < JOIN and (best[1] - p) @ v > .5 * best[0] * np.hypot(*v):
                out.append(dict(x=round(float(p[0]), 3), y=round(float(p[1]), 3), width=round(best[0], 3), a=p.round(3).tolist(), b=best[1].round(3).tolist(), wall=w.get("name", "")))
    return out


def check(walls, route, res=RES):
    """線の点検。問題の一覧 problems は kind が
    gap = 外へ抜けるすき間 / cross = 走った線が壁を通る / near = 走った線に近すぎる / end = つながっていない端"""
    walls = usable(walls); R = dens(route, .05, True); pr = []; closed = True
    if not walls:
        return dict(ok=False, problems=[], leak_list_complete=False, route_min=None, length=0., count=0)
    wp = np.concatenate([dens(w["points"]) for w in walls])
    if len(R):
        lo, wh = frame(walls, R, res)
        G, _, closed = gaps(draw(walls, lo, wh, res), R, lo, wp, res)
        pr += [dict(kind="gap", **g) for g in G]
        d = cKDTree(wp).query(R)[0]; bad = d < CAR; k = 0
        while k < len(d):
            if bad[k]:
                e = k
                while e + 1 < len(d) and bad[e + 1]:
                    e += 1
                m = k + d[k:e + 1].argmin()
                pr.append(dict(kind="cross" if d[m] < .03 else "near", x=round(float(R[m, 0]), 3), y=round(float(R[m, 1]), 3), width=round(float(d[m]), 3)))
                k = e
            k += 1
    pr += [dict(kind="end", **g) for g in loose_ends(walls)]
    L = sum(float(np.hypot(*np.diff(np.asarray(w["points"], float), axis=0).T).sum()) for w in walls)
    return dict(ok=closed and not any(p["kind"] in ("gap", "cross") for p in pr), problems=pr, leak_list_complete=closed,
                route_min=round(float(d.min()), 3) if len(R) else None, length=round(L, 2), count=len(walls))


def raster(walls, route, res=RES, lo=None, wh=None):
    """地図の画像(行0が上 = そのまま保存する向き)、左下の座標。すき間があっても止めず、仮にふさいだ内側を「走れる所」にする"""
    walls = usable(walls); R = dens(route, .05, True)
    if lo is None:
        lo, wh = frame(walls, R, res)
    W = draw(walls, lo, wh, res)
    if len(R) and walls:
        wp = np.concatenate([dens(w["points"]) for w in walls])
        _, S, closed = gaps(W, R, lo, wp, res)
        F = region(S, R, lo, res) & ~W
        if not closed:                           # ふさぎきれない時は、走った線の近くだけ
            gx, gy = np.meshgrid(np.arange(wh[0]), np.arange(wh[1]))
            F &= (cKDTree(R).query(np.c_[gx.ravel(), gy.ravel()] * res + res / 2 + lo)[0] < .6).reshape(F.shape)
    else:
        F = np.zeros_like(W)
    return np.where(W, WALL, np.where(F, FREE, UNKNOWN)).astype("u1")[::-1], lo


def yaml_text(png, lo, res=RES):
    return (f"image: {png}\nmode: trinary\nresolution: {res:.6g}\norigin: [{lo[0]:.4f}, {lo[1]:.4f}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


def centerline(walls, route, limit=3.):
    """走った線を 0.1 m ごとにし、右と左の壁までの幅を付ける。[[x, y, 右, 左], ...]"""
    r = dens(route, .1, True)
    if len(r) < 3:
        return []
    wp = np.concatenate([dens(w["points"]) for w in usable(walls)])
    g = np.roll(r, -1, 0) - np.roll(r, 1, 0); g /= np.linalg.norm(g, axis=1)[:, None]; out = []
    for p, t in zip(r, g):
        v = wp - p; al = v @ t; sd = v @ np.array([-t[1], t[0]]); m = abs(al) < .06; a, b = m & (sd < 0), m & (sd > 0)
        out.append([*p, min(-sd[a].max(), limit) if a.any() else limit, min(sd[b].min(), limit) if b.any() else limit])
    return out
