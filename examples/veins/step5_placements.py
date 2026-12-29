#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step5_placements.py   (VM, 시뮬레이션 0회 — 패턴마다 커버리지 행렬 처음 1회 수 분, 이후 캐시)
================================================================
교통 패턴(P1/P2/P3)별로 모든 방법의 RSU 배치를 만들고, 방법×K 계산 시간을 잰다.
방법 (8개)
  Grid top-K           : 150m 격자 340곳 각각 단독 커버 계산 → 점수 높은 순 K개 (다중 RSU 격자 비교군)
  Greedy-교차로        : algo1 수정 (교차로 111곳, 한계이득)
  Greedy-전체교차로    : algo7 수정 (교차점 195곳, 한계이득)
  GA-집합 (도로점)     : 개체 = K개 좌표 그룹, 도로 위 25m 간격 3,236곳
  GA-연속그룹          : 개체 = K개 연속 좌표 그룹, 후보·격자 없음. 지난주 algo4와 같은 토너먼트(3)·엘리트(1)·σ 150→5m,
                         교차는 짝지은 RSU 단위 균등 교차, 돌연변이는 RSU 단위, 첫 세대는 차량 위치에서 (--cga-ops/--cga-init)
  GA-연속그룹 (기존 연산): 이전 실행분(좌표 가중평균 교차 + 지도 전체 랜덤 초기화), --only-cga 때 이름만 바꿔 보존
  PPO / DQN            : 순차 배치 강화학습 (패턴마다 그 패턴 데이터로 따로 학습)
  최적해(ILP)          : 교차점 195곳 정수계획 (참고 상한)
시간 기록 (timing.csv)
  Prep_s   : 방법이 K와 상관없이 한 번 하는 준비 (후보지 커버리지 행렬 / 격자 점수 계산)
  Train_s  : 강화학습 학습 시간 (따로 표기)
  Time_K_s : 그 K 하나를 푸는 데 걸린 시간 (Greedy도 K마다 처음부터 다시 풀어서 잼)
출력: experiment_results/step5/<패턴>/placements.csv, timing.csv,
      fig_pred_cover_and_time.png (예측 커버·K별 시간), map_K5.png / map_K10.png (방법별 배치 지도)
실행: python3 -u step5_placements.py --patterns P1,P2,P3 2>&1 | tee step5_place_log.txt
      Darmstadt: python3 -u step5_placements.py --patterns DA_P1,DA_P2,DA_P3 2>&1 | tee step6_place_log.txt
      연속 GA만 다시: python3 -u step5_placements.py --only-cga 2>&1 | tee step5_cga_log.txt
================================================================
"""
import argparse
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
from rsu_lib.surrogate import Surrogate  # noqa: E402
from rsu_lib import candidates as CA  # noqa: E402
from rsu_lib import scenario as SC  # noqa: E402
from rsu_lib.placement import CoverageMatrix, greedy_marginal, SetGA  # noqa: E402
from rsu_lib.rl import PPOAgent, DQNAgent  # noqa: E402

OUT = os.path.join("experiment_results", "step5")
KS = list(range(1, 11))


def cm_from(coords, M, ids=None):
    cm = object.__new__(CoverageMatrix)
    cm.coords, cm.M = np.asarray(coords, float), M
    cm.ids = ids or [f"c{i}" for i in range(len(coords))]
    cm.n_pts, cm.w = M.shape[1], np.ones(M.shape[1])
    cm.single = M.mean(1) * 100
    return cm


def grid_points(net, R, step=150.0, near=100.0):
    """다른 지도용 격자: 지도 전체 150m 간격 점 중 도로에서 100m 안 (Erlangen 격자 340곳과 같은 기준)"""
    W, H = SC.size(net)
    gx, gy = np.meshgrid(np.arange(25 + step / 2, W, step), np.arange(25 + step / 2, H, step))
    G = np.c_[gx.ravel(), gy.ravel()]
    Rr = np.asarray(R)
    keep = [np.hypot(Rr[:, 0] - x, Rr[:, 1] - y).min() <= near for x, y in G]
    return [tuple(p) for p in G[keep]]


def build(S, pdir, F, force=False, road_step=25.0, need_R=True):
    cand = {"A": [(x, y) for _, x, y in CA.intersections(F["net"])],
            "B": [(x, y) for _, x, y in CA.all_junctions(F["net"])]}
    road = [tuple(p) for p in CA.road_points(F["net"], road_step)]
    if need_R:
        cand["R"] = road
    if F["grid"]:
        g = pd.read_csv(F["grid"], encoding="utf-8-sig")
        cand["G"] = list(zip(g.Sim_X, g.Sim_Y))
    else:
        cand["G"] = grid_points(F["net"], road)
    cache = os.path.join(pdir, "_coverage_cache.npz")
    if os.path.exists(cache) and not force:
        z = np.load(cache)
        cand = {k: v for k, v in cand.items() if k in z.files}
        mats = {k: np.unpackbits(z[k], axis=1)[:, : len(S.pts)].astype(bool) for k in cand}
        secs = json.loads(str(z["secs"]))
        print("  커버리지 행렬: 캐시 사용", {k: f"{v:.0f}s" for k, v in secs.items()})
    else:
        mats, secs = {}, {}
        for k, pts in cand.items():
            t = time.time()
            mats[k] = np.vstack([S.covered(p) for p in pts])
            secs[k] = time.time() - t
            print(f"  커버리지 행렬 {k}: {len(pts)}곳 {secs[k]:.0f}s", flush=True)
        np.savez_compressed(cache, secs=json.dumps(secs), **{k: np.packbits(v, axis=1) for k, v in mats.items()})
    return {k: cm_from(cand[k], mats[k]) for k in cand}, secs


def run_pattern(p, a):
    pdir = os.path.join(OUT, p)
    os.makedirs(pdir, exist_ok=True)
    F = SC.use(p)
    snap = F["snap"]
    if not os.path.exists(snap):
        sys.exit(f"{snap} 없음 → 먼저 python3 step5_snapshots.py --patterns {p}")
    print(f"\n===== {p} ({F['map']}) =====")
    S = Surrogate(F["poly"], snap)
    if a.only_cga:
        return rerun_cga(S, p, pdir, a)
    cms, secs = build(S, pdir, F, a.force_matrix, a.road_step, need_R=a.with_setga)
    if a.only:
        return rerun_only(S, F, p, pdir, a, cms, secs)
    A, B, G = cms["A"], cms["B"], cms["G"]
    R = cms.get("R")
    place, timing = [], []

    def add(m, K, coords, t):
        coords = [[round(float(x), 2), round(float(y), 2)] for x, y in coords]
        place.append(dict(Pattern=p, Method=m, K=K, Coords=json.dumps(coords),
                          Pred_Cover=round(S.cover_pct([tuple(c) for c in coords]), 2), Time_K_s=round(t, 4)))

    def tick():
        return time.perf_counter()

    # 1) Grid top-K
    for K in KS:
        t = tick(); sel = list(np.argsort(-G.single, kind="stable")[:K]); add("Grid top-K", K, G.coords[sel], tick() - t)
    timing.append(dict(Method="Grid top-K", Prep_s=secs["G"], Train_s=0))
    # 2,3) Greedy
    for cm, lab, key in ((A, "Greedy-교차로", "A"), (B, "Greedy-전체교차로", "B")):
        for K in KS:
            t = tick(); sel = greedy_marginal(cm, K)[0]; add(lab, K, cm.coords[sel], tick() - t)
        timing.append(dict(Method=lab, Prep_s=secs[key], Train_s=0))
    # 4) 집합 GA (이번 비교에서는 기본 제외, --with-setga 로 포함)
    for K in (KS if a.with_setga else []):
        t = tick(); best = None
        for run in range(a.ga_runs):
            ind, f, _ = SetGA(R, K, pop=40, gens=60, seed=run).run()
            if best is None or f > best[1]:
                best = (ind, f)
        add("GA-집합 (도로점)", K, R.coords[best[0]], tick() - t)
        print(f"  Set-GA K={K}: {best[1]:.2f}%", flush=True)
    if a.with_setga:
        timing.append(dict(Method="GA-집합 (도로점)", Prep_s=secs["R"], Train_s=0))
    # 4b) 연속 그룹 GA v3 (제안): 커버 지도 미리 계산 → 평가 즉시
    tp, rows3 = cga3(S, F, pdir, a)
    for K, X, sec in rows3:
        add(V3, K, X, sec)
    timing.append(dict(Method=V3, Prep_s=tp, Train_s=0))
    # 4c) 같은 GA, 교차점 후보 (최적해와 같은 조건)
    for K, X, sec in ga_junction(B, S, a):
        add(V3J, K, X, sec)
    timing.append(dict(Method=V3J, Prep_s=secs["B"], Train_s=0))
    # 5) 연속 그룹 GA (격자·후보 없음, 개체 = K개 연속 좌표, 첫 세대는 차량 위치에서)
    if a.cga_ks:
        for K, X, sec in cga(S, a):
            add("GA-연속그룹", K, X, sec)
        timing.append(dict(Method="GA-연속그룹", Prep_s=0, Train_s=0))
    # 6,7) RL — 그 패턴의 앞 70% 시간대 30장 창 12개로 학습
    sn = S.snap.snapshot_no.to_numpy()
    cut = np.quantile(sn, 0.7)
    rng = np.random.default_rng(0)
    train = []
    for _ in range(12):
        s0 = rng.integers(sn.min(), cut - 30)
        train.append(B.subset_points((sn >= s0) & (sn < s0 + 30)))
    for lab, Ag, kw in (("PPO", PPOAgent, dict(iters=a.ppo_iters, episodes=8, log_every=0)),
                        ("DQN", DQNAgent, dict(episodes=a.dqn_eps, log_every=0))):
        ag = Ag(seed=0)
        t = tick(); ag.train(train, **kw); tr = tick() - t
        print(f"  {lab} 학습 {tr:.1f}s", flush=True)
        for K in KS:
            t = tick()
            sel = ag.run_episode(B, K, greedy=True)[0] if lab == "PPO" else ag.run_episode(B, K)[0]
            add(lab, K, B.coords[sel], tick() - t)
        timing.append(dict(Method=lab, Prep_s=secs["B"], Train_s=tr))
    # 8) 최적해
    try:
        from rsu_lib.optimal import max_cover_optimal
        for K in KS:
            t = tick(); sel = max_cover_optimal(B, K, 60)[0]; add("최적해(ILP)", K, B.coords[sel], tick() - t)
        timing.append(dict(Method="최적해(ILP)", Prep_s=secs["B"], Train_s=0))
        bf_check(B, p, pdir, a)
    except Exception as e:
        print("  (최적해 생략:", e, ")")

    save(S, pd.DataFrame(place), pd.DataFrame(timing), p, pdir)


V3 = "GA-연속그룹 v3"
V3J = "GA-그룹 (교차점)"   # 같은 GA를 최적해와 같은 후보(교차점)에서: 공정 비교용
V3N = "GA-연속그룹 (교차로 30m)"   # 같은 GA, 후보 = 교차점 반경 30m 안의 5m 격자 칸 (교차로 설비만 쓰는 현실적 조건)
V3EJ = "GA-연속그룹 (도로변+교차로)"  # 같은 GA, 후보 = 도로변 edge_radius m 안 + 교차로 면 + 교차점 195곳 (ILP 후보 전부 포함)
V3E = "GA-연속그룹 (도로변)"        # 같은 GA, 후보 = 도로 중심선에서 edge_radius(10m) 안의 격자 칸 (도로에 붙여 설치)
V3_NO = "GA-연속그룹 v3 (차폐 미고려)"     # 같은 GA, 배치를 정할 때만 건물 감쇠를 뺀 근사 모델 사용 (평가·시뮬은 건물 포함)
GR_NO = "Greedy-교차로 (차폐 미고려)"      # 교차로 정보 기반 그리디, 배치를 정할 때만 건물 감쇠 제외
GR_ROAD = "Greedy-교차로 (도로 정보만)"    # 차량 위치 없이 도로 위 10m 간격 점을 수요로 보고 고르는 그리디 (교통 데이터 불필요)


def ga_junction(B, S, a):
    """GA v3와 같은 연산·예산, 후보만 교차점(최적해·Greedy·RL과 동일)"""
    from rsu_lib.lattice_ga import CoverLattice, LatticeGA
    cl = CoverLattice.from_matrix(B)
    rows = []
    for K in KS:
        t = time.perf_counter(); best = None
        for run in range(a.cga3_runs):
            X, f, _ = LatticeGA(cl, K, pop=a.cga3_pop, gens=a.cga3_gens, seed=run, init_pts=S.pts,
                                sigma_min=cl.spacing).run()
            if best is None or f > best[1]:
                best = (X, f)
        sec = time.perf_counter() - t
        print(f"  GA (교차점) K={K}: {best[1]:.2f}%  {sec:.1f}s", flush=True)
        rows.append((K, best[0], sec))
    return rows


def cga3(S, F, pdir, a):
    """연속 그룹 GA v3: 도로 ±buffer m 안을 step m 간격으로 미리 계산한 커버 지도 + 큰 예산 GA. 반환 (준비 초, [(K, 좌표, 초)])"""
    from rsu_lib.lattice_ga import CoverLattice, LatticeGA
    cl = CoverLattice(S, F["net"], step=a.lat_step, buffer=a.lat_buffer,
                      cache=os.path.join(pdir, f"_lattice_{a.lat_step:g}m_{a.lat_buffer:g}m.npz"), workers=a.workers)
    rows = []
    for K in KS:
        t = time.perf_counter(); best = None
        for run in range(a.cga3_runs):
            X, f, _ = LatticeGA(cl, K, pop=a.cga3_pop, gens=a.cga3_gens, seed=run, init_pts=S.pts).run()
            if best is None or f > best[1]:
                best = (X, f)
        sec = time.perf_counter() - t
        print(f"  연속 GA v3 K={K}: {best[1]:.2f}%  {sec:.1f}s", flush=True)
        rows.append((K, best[0], sec))
    return cl.prep_s, rows


def cga3_near(S, F, B, pdir, a):
    """연속 GA v3와 같은 연산·예산, 후보만 '교차점 반경 near m 안'의 격자 칸으로 제한"""
    from rsu_lib.lattice_ga import CoverLattice, LatticeGA
    from scipy.spatial import cKDTree
    cl = CoverLattice(S, F["net"], step=a.lat_step, buffer=a.lat_buffer,
                      cache=os.path.join(pdir, f"_lattice_{a.lat_step:g}m_{a.lat_buffer:g}m.npz"), workers=a.workers)
    d, _ = cKDTree(np.asarray(B.coords, float)).query(cl.coords)
    sub = cl.subset(d <= a.near_radius)
    print(f"  교차로 {a.near_radius:g}m 후보: {len(sub.coords)}칸 (전체 {len(cl.coords)}칸 중)", flush=True)
    rows = []
    for K in KS:
        t = time.perf_counter(); best = None
        for run in range(a.cga3_runs):
            X, f, _ = LatticeGA(sub, K, pop=a.cga3_pop, gens=a.cga3_gens, seed=run, init_pts=S.pts).run()
            if best is None or f > best[1]:
                best = (X, f)
        sec = time.perf_counter() - t
        print(f"  연속 GA (교차로 {a.near_radius:g}m) K={K}: {best[1]:.2f}%  {sec:.1f}s", flush=True)
        rows.append((K, best[0], sec))
    return cl.prep_s, rows


def _lattice(S, F, pdir, a, tag=""):
    from rsu_lib.lattice_ga import CoverLattice
    return CoverLattice(S, F["net"], step=a.lat_step, buffer=a.lat_buffer, workers=a.workers,
                        cache=os.path.join(pdir, f"_lattice_{a.lat_step:g}m_{a.lat_buffer:g}m{tag}.npz"))


def _ga_rows(cl, S, a, label):
    from rsu_lib.lattice_ga import LatticeGA
    rows = []
    for K in KS:
        t = time.perf_counter(); best = None
        for run in range(a.cga3_runs):
            X, f, _ = LatticeGA(cl, K, pop=a.cga3_pop, gens=a.cga3_gens, seed=run, init_pts=S.pts).run()
            if best is None or f > best[1]:
                best = (X, f)
        sec = time.perf_counter() - t
        print(f"  {label} K={K}: {best[1]:.2f}% (배치 결정용 모델 기준)  {sec:.1f}s", flush=True)
        rows.append((K, best[0], sec))
    return rows


def cga3_edge(S, F, pdir, a):
    """연속 GA v3와 같은 연산·예산, 후보만 '도로 중심선에서 edge_radius m 안'의 격자 칸 (도로에 붙여 설치)"""
    from scipy.spatial import cKDTree
    cl = _lattice(S, F, pdir, a)
    d, _ = cKDTree(np.asarray(CA.road_points(F["net"], 1.0), float)).query(cl.coords)
    sub = cl.subset(d <= a.edge_radius)
    print(f"  도로변 {a.edge_radius:g}m 후보: {len(sub.coords)}칸 (전체 {len(cl.coords)}칸 중)", flush=True)
    return cl.prep_s, _ga_rows(sub, S, a, f"연속 GA (도로변 {a.edge_radius:g}m)")


def _edge_junc(cl, F, a, B_coords, B_M):
    """후보 = 도로 중심선 edge_radius m 안 칸 + 교차로 다각형 안 칸 + 교차점(B) 점. 칸별 커버 값은 cl 것을 재사용
    (SUMO 도로 중심선은 교차로 경계에서 끊겨 교차점 중심이 도로변 후보에서 빠지는 문제 보완)"""
    from scipy.spatial import cKDTree
    from matplotlib.path import Path
    d, _ = cKDTree(np.asarray(CA.road_points(F["net"], 1.0), float)).query(cl.coords)
    road = d <= a.edge_radius
    inj = np.zeros(len(cl.coords), bool)
    for P in CA.junction_shapes(F["net"]):
        inj |= Path(P).contains_points(cl.coords)
    sub = cl.subset(road | inj)
    Bp = np.packbits(np.asarray(B_M, bool), axis=1)
    assert Bp.shape[1] == sub.packed.shape[1], "교차점 커버와 격자 커버의 차량 위치 수가 다름"
    sub.coords = np.vstack([sub.coords, np.asarray(B_coords, float)])
    sub.packed = np.vstack([sub.packed, Bp])
    sub.tree = cKDTree(sub.coords)
    sub.lo, sub.hi = sub.coords.min(0), sub.coords.max(0)
    print(f"  도로변 {a.edge_radius:g}m + 교차로 후보: {len(sub.coords)}칸 (도로변 {road.sum()}, 교차로 면에서 추가 {(inj & ~road).sum()}, 교차점 {len(B_coords)})", flush=True)
    return sub


def cga3_edge_junc(S, F, pdir, a, B):
    """도로변 + 교차로 후보에서 연속 GA (교차점 195곳 = ILP 후보 전부 포함)"""
    cl = _lattice(S, F, pdir, a)
    sub = _edge_junc(cl, F, a, B.coords, B.M)
    return cl.prep_s, _ga_rows(sub, S, a, f"연속 GA (도로변 {a.edge_radius:g}m+교차로)")


def _ga_cand(cl0, S0, F, a, B):
    """차폐 미고려 GA의 후보: --ga-cand edgej(기본) = 주 설정과 같은 도로변+교차로, v3 = 기존 도로 ±30m.
    교차점 커버는 배치 결정 모델(S0)로 다시 계산"""
    if a.ga_cand == "v3":
        return cl0, "GA-연속그룹 v3 ({})"
    M0 = np.vstack([S0.covered(tuple(c)) for c in B.coords])
    return _edge_junc(cl0, F, a, B.coords, M0), "GA-연속그룹 (도로변+교차로, {})"


def no_obstacle(S, F, pdir, a, A, B):
    """차폐 미고려 비교: 건물 감쇠를 뺀 근사 모델(자유공간만)로 배치를 정함 → 반환 (GA 준비초, GA rows, 그리디 준비초, 그리디 rows)"""
    S0 = Surrogate(F["poly"], F["snap"], obstacles=False)
    cl0 = _lattice(S0, F, pdir, a, tag="_noobs")
    sub0, name = _ga_cand(cl0, S0, F, a, B)
    ga = _ga_rows(sub0, S0, a, "연속 GA (차폐 미고려)")
    t = time.time()
    A0 = cm_from(A.coords, np.vstack([S0.covered(tuple(c)) for c in A.coords]))
    prep_g = time.time() - t
    gr = []
    for K in KS:
        t = time.perf_counter(); sel = greedy_marginal(A0, K)[0]; sec = time.perf_counter() - t
        gr.append((K, A.coords[sel], sec))
        print(f"  그리디-교차로 (차폐 미고려) K={K}: {A0.cover(sel):.2f}% (배치 결정용 모델 기준)", flush=True)
    return cl0.prep_s, ga, prep_g, gr, name.format("차폐 미고려")


def road_only_greedy(S, F, A, a):
    """차량 위치(궤적) 없이 도로 위 road_demand_step m 간격 점을 수요로 삼아 교차로 그리디 → (준비초, rows)"""
    t = time.time()
    Sr = Surrogate(F["poly"], F["snap"])
    Sr.pts = np.asarray(CA.road_points(F["net"], a.road_demand_step), float)
    Sr._cache = {}
    Ar = cm_from(A.coords, np.vstack([Sr.covered(tuple(c)) for c in A.coords]))
    prep = time.time() - t
    print(f"  도로 정보만: 도로 점 {len(Sr.pts)}개, 교차로 {len(A.coords)}곳 {prep:.0f}s", flush=True)
    rows = []
    for K in KS:
        t = time.perf_counter(); sel = greedy_marginal(Ar, K)[0]; sec = time.perf_counter() - t
        rows.append((K, A.coords[sel], sec))
    return prep, rows


def unaware_models(S, F, pdir, a, A, B):
    """차폐 미고려 비교 ②③: 원형 범위(diskR) / 도심 경로 손실 지수(expA) 모델로 배치를 정함 (평가는 건물 포함 모델)
    반환: [(방법 이름, 준비초, rows)]"""
    out = []
    for tag in [t.strip() for t in a.unaware_models.split(",") if t.strip()]:
        if tag.startswith("disk"):
            r = float(tag[4:]); S0 = Surrogate(F["poly"], F["snap"], obstacles=False, disk_r=r); lab = f"원형 R{r:g}m"
        else:
            e = float(tag[3:]); S0 = Surrogate(F["poly"], F["snap"], obstacles=False, pl_exp=e); lab = f"경로손실 지수{e:g}"
        cl0 = _lattice(S0, F, pdir, a, tag="_" + tag)
        sub0, name = _ga_cand(cl0, S0, F, a, B)
        out.append((name.format(lab), cl0.prep_s, _ga_rows(sub0, S0, a, f"연속 GA ({lab})")))
        t = time.time()
        A0 = cm_from(A.coords, np.vstack([S0.covered(tuple(c)) for c in A.coords]))
        tg = time.time() - t
        gr = []
        for K in KS:
            t = time.perf_counter(); sel = greedy_marginal(A0, K)[0]; gr.append((K, A.coords[sel], time.perf_counter() - t))
        out.append((f"Greedy-교차로 ({lab})", tg, gr))
    return out


def bf_check(B, p, pdir, a):
    """최적해 검증: 교차점 후보에서 K곳 조합 전수 조사(가지치기) ↔ ILP 값 비교 → optimal_check.csv"""
    from rsu_lib.bruteforce import brute_force_max_cover
    from rsu_lib.optimal import max_cover_optimal
    rows = []
    for K in KS:
        t = time.perf_counter(); isel, ival, st, gap = max_cover_optimal(B, K, 60); it = time.perf_counter() - t
        if K <= a.bf_max_k:
            sel, val, fin, nodes, sec = brute_force_max_cover(B.M, K, incumbent=isel, time_limit=a.bf_time)
        else:
            val, fin, nodes, sec = float("nan"), False, 0, 0.0
        rows.append(dict(Pattern=p, K=K, ILP_cover=round(ival, 3), ILP_s=round(it, 3), BF_cover=round(val, 3),
                         BF_finished=fin, BF_nodes=nodes, BF_s=round(sec, 2),
                         Same=bool(fin and abs(val - ival) < 1e-9)))
        print(f"  최적해 검증 K={K}: ILP {ival:.2f}%  전수조사 {val:.2f}% {'(끝까지)' if fin else '(생략/시간초과)'} {sec:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(pdir, "optimal_check.csv"), index=False, encoding="utf-8-sig")


def rerun_only(S, F, p, pdir, a, cms, secs):
    """--only v3,bf : 지정한 것만 다시 돌려 기존 placements.csv / timing.csv 에 반영"""
    todo = [x.strip() for x in a.only.split(",")]
    P = pd.read_csv(os.path.join(pdir, "placements.csv"), encoding="utf-8-sig")
    T = pd.read_csv(os.path.join(pdir, "timing.csv"), encoding="utf-8-sig")[["Method", "Prep_s", "Train_s"]]
    if "v3" in todo:
        tp, rows3 = cga3(S, F, pdir, a)
        P, T = P[P.Method != V3], T[T.Method != V3]
        new = []
        for K, X, sec in rows3:
            c = [[round(float(x), 2), round(float(y), 2)] for x, y in X]
            new.append(dict(Pattern=p, Method=V3, K=K, Coords=json.dumps(c),
                            Pred_Cover=round(S.cover_pct([tuple(q) for q in c]), 2), Time_K_s=round(sec, 4)))
        P = pd.concat([P, pd.DataFrame(new)], ignore_index=True)
        T = pd.concat([T, pd.DataFrame([dict(Method=V3, Prep_s=tp, Train_s=0)])], ignore_index=True)
    if "v3j" in todo:
        P, T = P[P.Method != V3J], T[T.Method != V3J]
        new = []
        for K, X, sec in ga_junction(cms["B"], S, a):
            c = [[round(float(x), 2), round(float(y), 2)] for x, y in X]
            new.append(dict(Pattern=p, Method=V3J, K=K, Coords=json.dumps(c),
                            Pred_Cover=round(S.cover_pct([tuple(q) for q in c]), 2), Time_K_s=round(sec, 4)))
        P = pd.concat([P, pd.DataFrame(new)], ignore_index=True)
        T = pd.concat([T, pd.DataFrame([dict(Method=V3J, Prep_s=secs["B"], Train_s=0)])], ignore_index=True)
    if "v3n" in todo:
        tp, rowsn = cga3_near(S, F, cms["B"], pdir, a)
        P, T = P[P.Method != V3N], T[T.Method != V3N]
        new = []
        for K, X, sec in rowsn:
            c = [[round(float(x), 2), round(float(y), 2)] for x, y in X]
            new.append(dict(Pattern=p, Method=V3N, K=K, Coords=json.dumps(c),
                            Pred_Cover=round(S.cover_pct([tuple(q) for q in c]), 2), Time_K_s=round(sec, 4)))
        P = pd.concat([P, pd.DataFrame(new)], ignore_index=True)
        T = pd.concat([T, pd.DataFrame([dict(Method=V3N, Prep_s=tp, Train_s=0)])], ignore_index=True)
    def put(P, T, m, rows, prep):
        P, T = P[P.Method != m], T[T.Method != m]
        new = []
        for K, X, sec in rows:
            c = [[round(float(x), 2), round(float(y), 2)] for x, y in X]
            new.append(dict(Pattern=p, Method=m, K=K, Coords=json.dumps(c),
                            Pred_Cover=round(S.cover_pct([tuple(q) for q in c]), 2), Time_K_s=round(sec, 4)))
            print(f"    → {m} K={K}: 건물 포함 근사 커버 {new[-1]['Pred_Cover']:.2f}%", flush=True)
        return (pd.concat([P, pd.DataFrame(new)], ignore_index=True),
                pd.concat([T, pd.DataFrame([dict(Method=m, Prep_s=prep, Train_s=0)])], ignore_index=True))
    if "v3e" in todo:
        tp, rows = cga3_edge(S, F, pdir, a)
        P, T = put(P, T, V3E, rows, tp)
    if "v3ej" in todo:
        tp, rows = cga3_edge_junc(S, F, pdir, a, cms["B"])
        P, T = put(P, T, V3EJ, rows, tp)
    if "noobs" in todo:
        tp, ga, tg, gr, gname = no_obstacle(S, F, pdir, a, cms["A"], cms["B"])
        P, T = put(P, T, gname, ga, tp)
        P, T = put(P, T, GR_NO, gr, secs["A"] + tg)
    if "unaware" in todo:
        for m, tp, rows in unaware_models(S, F, pdir, a, cms["A"], cms["B"]):
            P, T = put(P, T, m, rows, tp)
    if "road" in todo:
        tp, rows = road_only_greedy(S, F, cms["A"], a)
        P, T = put(P, T, GR_ROAD, rows, tp)
    if "bf" in todo:
        bf_check(cms["B"], p, pdir, a)
    save(S, P, T, p, pdir)


def cga(S, a):
    from step4_ga_continuous import ContinuousGroupGA
    for K in [int(k) for k in a.cga_ks.split(",")]:
        t = time.perf_counter(); best = None
        for run in range(a.cga_runs):
            X, f, _ = ContinuousGroupGA(S, K, pop=a.cga_pop, gens=a.cga_gens, seed=run, init=a.cga_init, ops=a.cga_ops).run()
            if best is None or f > best[1]:
                best = (X, f)
        sec = time.perf_counter() - t
        print(f"  연속 GA K={K}: {best[1]:.2f}%  {sec:.0f}s", flush=True)
        yield K, best[0], sec


def rerun_cga(S, p, pdir, a):
    """연속 그룹 GA만 다시: 기존 결과는 'GA-연속그룹 (기존 연산)'로 이름만 바꿔 남김"""
    P = pd.read_csv(os.path.join(pdir, "placements.csv"), encoding="utf-8-sig")
    T = pd.read_csv(os.path.join(pdir, "timing.csv"), encoding="utf-8-sig")[["Method", "Prep_s", "Train_s"]]
    old = "GA-연속그룹 (기존 연산)"
    if old not in set(P.Method):
        P.loc[P.Method == "GA-연속그룹", "Method"] = old
        T.loc[T.Method == "GA-연속그룹", "Method"] = old
    P = P[P.Method != "GA-연속그룹"]
    T = T[T.Method != "GA-연속그룹"]
    rows = []
    for K, X, sec in cga(S, a):
        c = [[round(float(x), 2), round(float(y), 2)] for x, y in X]
        rows.append(dict(Pattern=p, Method="GA-연속그룹", K=K, Coords=json.dumps(c),
                         Pred_Cover=round(S.cover_pct([tuple(q) for q in c]), 2), Time_K_s=round(sec, 4)))
    P = pd.concat([P, pd.DataFrame(rows)], ignore_index=True)
    T = pd.concat([T, pd.DataFrame([dict(Method="GA-연속그룹", Prep_s=0, Train_s=0)])], ignore_index=True)
    save(S, P, T, p, pdir)


def save(S, P, T, p, pdir):
    P.to_csv(os.path.join(pdir, "placements.csv"), index=False, encoding="utf-8-sig")
    tk = P.pivot_table(index="Method", columns="K", values="Time_K_s")
    tk.columns = [f"K{k}_s" for k in tk.columns]
    T = T.merge(tk, left_on="Method", right_index=True, how="left")
    T["Sum_K_s"] = tk.sum(axis=1).reindex(T.Method).to_numpy()
    T["Total_s"] = T.Prep_s + T.Train_s + T.Sum_K_s
    T.round(4).to_csv(os.path.join(pdir, "timing.csv"), index=False, encoding="utf-8-sig")
    figures(S, P, T, p, pdir)
    print(P.pivot_table(index="K", columns="Method", values="Pred_Cover").round(1).to_string())
    print(T[["Method", "Prep_s", "Train_s", "Sum_K_s", "Total_s"]].round(2).to_string(index=False))


EN = {"GA-그룹 (교차점)": "Group-GA (junction candidates)", "GA-연속그룹 v3": "Continuous group-GA v3 (proposed)", "GA-연속그룹 (기존 연산)": "Continuous group-GA v1 (old operators)", "Grid top-K": "Grid top-K", "Greedy-교차로": "Greedy-intersection", "Greedy-전체교차로": "Greedy-all junctions",
      "GA-집합 (도로점)": "Set-GA", "GA-연속그룹": "Continuous group-GA v2", "PPO": "PPO", "DQN": "DQN", "최적해(ILP)": "ILP (optimal)"}
COL = {"GA-그룹 (교차점)": "#d4a017", "GA-연속그룹 v3": "#ff7f0e", "GA-연속그룹 (기존 연산)": "#f3d27a", "Grid top-K": "#8d8c86", "Greedy-교차로": "#2a6fdb", "Greedy-전체교차로": "#1b998b", "GA-집합 (도로점)": "#eb6834",
       "GA-연속그룹": "#e3a008", "PPO": "#8e44ad", "DQN": "#c0392b", "최적해(ILP)": "#0b0b0b"}


class _Fallback(dict):
    """이름표·색이 정해지지 않은 새 방법(예: 원형 R300m)도 그림·보고서에서 오류 없이 쓰기 위한 기본값"""
    def __init__(self, d, default=None):
        super().__init__(d); self.default = default

    def __missing__(self, k):
        return k if self.default is None else self.default


EN = _Fallback(EN)
COL = _Fallback(COL, "#999999")


def figures(S, P, T, p, pdir):
    """예측 커버 곡선, K별 계산 시간, K=5/10 배치 지도 (방법별)"""
    ms = [m for m in EN if m in set(P.Method)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for m in ms:
        s = P[P.Method == m].sort_values("K")
        axes[0].plot(s.K, s.Pred_Cover, marker="o", ms=3.5, lw=1.6, color=COL[m], label=EN[m],
                     ls=":" if m == "최적해(ILP)" else "-")
        axes[1].plot(s.K, s.Time_K_s.clip(lower=1e-5), marker="o", ms=3.5, lw=1.6, color=COL[m], label=EN[m])
    axes[0].set_ylabel("Predicted coverage ≈ service ratio (%)"); axes[0].set_title(f"{p}: coverage by method", loc="left", fontsize=11)
    axes[1].set_yscale("log"); axes[1].set_ylabel("Time to solve one K (s, log)")
    axes[1].set_title(f"{p}: computation time per K (RL training excluded)", loc="left", fontsize=11)
    for ax in axes:
        ax.set_xlabel("K"); ax.grid(color="#e6e5e0")
    axes[0].legend(frameon=False, fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(pdir, "fig_pred_cover_and_time.png"), dpi=150); plt.close()
    for K in (5, 10):
        sub = [m for m in ms if not P[(P.Method == m) & (P.K == K)].empty]
        nc = 4
        nr = int(np.ceil(len(sub) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 4.6 * nr), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax, m in zip(axes, sub):
            row = P[(P.Method == m) & (P.K == K)].iloc[0]
            c = np.array(json.loads(row.Coords))
            cov = np.zeros(len(S.pts), bool)
            for q in c:
                cov |= S.covered(tuple(q))
            ax.scatter(S.pts[~cov, 0], S.pts[~cov, 1], s=1.5, color="#d8d7d2")
            ax.scatter(S.pts[cov, 0], S.pts[cov, 1], s=1.5, color="#9cc3f0")
            ax.scatter(c[:, 0], c[:, 1], s=60, marker="X", color=COL[m], edgecolor="#0b0b0b", lw=0.6, zorder=5)
            ax.set_title(f"{EN[m]}: {row.Pred_Cover:.1f}%", fontsize=9, loc="left")
            W, H = SC.size(SC.files(p)["net"])
            ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[len(sub):]:
            ax.axis("off")
        fig.suptitle(f"{p}, K={K} placements (blue = vehicle positions covered, grey = not covered)", x=0.01, ha="left", fontsize=10)
        plt.tight_layout(); plt.savefig(os.path.join(pdir, f"map_K{K}.png"), dpi=140); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patterns", default="P1,P2,P3")
    ap.add_argument("--force-matrix", action="store_true")
    ap.add_argument("--ga-runs", type=int, default=2)
    ap.add_argument("--road-step", type=float, default=25.0, help="집합 GA 도로 위 후보점 간격(m). 큰 지도는 50")
    ap.add_argument("--cga-ks", default="", help="연속 GA v2 돌릴 K (기본 생략, 예: 1,2,...,10)")
    ap.add_argument("--with-setga", action="store_true", help="집합 GA도 실행 (기본 제외)")
    ap.add_argument("--only", default="", help="일부만 다시 돌려 기존 결과에 반영: v3 (연속 GA v3), v3j (같은 GA, 교차점 후보), v3n (같은 GA, 교차점 반경 30m 안), v3e (같은 GA, 도로변 10m 안), v3ej (도로변 + 교차로 면 + 교차점), noobs (차폐 미고려로 배치한 GA·그리디), road (도로 정보만 쓰는 교차로 그리디), unaware (원형 범위·경로 손실 지수로 배치한 GA·그리디), bf (최적해 전수조사 검증). 예: --only v3j")
    ap.add_argument("--lat-step", type=float, default=5.0, help="v3 커버 지도 간격(m)")
    ap.add_argument("--near-radius", type=float, default=30.0, help="v3n: 교차점 반경(m) 안의 격자 칸만 후보")
    ap.add_argument("--ga-cand", default="edgej", choices=["edgej", "v3"],
                    help="noobs·unaware의 GA 후보: edgej(기본) = 도로변 edge_radius m + 교차로 (주 설정과 같음), v3 = 기존 도로 ±30m")
    ap.add_argument("--edge-radius", type=float, default=3.6, help="v3e: 도로 중심선에서 이 거리(m) 안의 격자 칸만 후보 (도로에 붙여 설치)")
    ap.add_argument("--road-demand-step", type=float, default=10.0, help="road: 도로 정보만 그리디의 수요점 간격(m)")
    ap.add_argument("--unaware-models", default="disk200,disk300,disk400,disk500,exp2.2,exp2.5,exp2.7,exp3",
                    help="unaware: 차폐 미고려 비교 모델 (diskR = 원형 범위 R m, expA = 경로 손실 지수 A)")
    ap.add_argument("--lat-buffer", type=float, default=30.0, help="v3 커버 지도 범위: 도로 양옆(m)")
    ap.add_argument("--workers", type=int, default=0, help="커버 지도 병렬 계산 프로세스 수 (0 = CPU 전부)")
    ap.add_argument("--cga3-pop", type=int, default=50)
    ap.add_argument("--cga3-gens", type=int, default=150)
    ap.add_argument("--cga3-runs", type=int, default=6, help="GA 반복 실행 횟수 (가장 좋은 결과 사용)")
    ap.add_argument("--bf-max-k", type=int, default=5, help="전수조사로 검증할 최대 K (그 위는 ILP만)")
    ap.add_argument("--bf-time", type=int, default=600, help="K 하나 전수조사 시간 제한(초)")
    ap.add_argument("--cga-init", default="vehicles", choices=["vehicles", "uniform"],
                    help="첫 세대: vehicles=차량 위치에서 K개 / uniform=지도 전체 랜덤(지난주 algo4)")
    ap.add_argument("--cga-ops", default="gene", choices=["gene", "avg"],
                    help="gene=RSU 단위 균등 교차·돌연변이 / avg=좌표 가중평균 교차(지난주 algo4)")
    ap.add_argument("--only-cga", action="store_true", help="연속 그룹 GA만 다시 돌려 기존 placements.csv에 반영")
    ap.add_argument("--cga-runs", type=int, default=2, help="집합 GA와 같게 2회 중 최고")
    ap.add_argument("--cga-pop", type=int, default=20)
    ap.add_argument("--cga-gens", type=int, default=30)
    ap.add_argument("--ppo-iters", type=int, default=120)
    ap.add_argument("--dqn-eps", type=int, default=1200)
    a = ap.parse_args()
    t0 = time.time()
    for p in a.patterns.split(","):
        run_pattern(p, a)
    print(f"\n완료 {time.time() - t0:.0f}s → {OUT}/<패턴>/placements.csv  다음: step5_verify_sim.py")


if __name__ == "__main__":
    main()
