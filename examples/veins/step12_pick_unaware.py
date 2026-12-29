#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""step12_pick_unaware.py — 차폐 미고려 ②원형 범위 ③경로 손실 지수 중 건물 포함 근사 커버가 가장 높은 설정을 골라
   시뮬레이션할 방법 이름(--methods 인자)을 출력.  실행: python3 step12_pick_unaware.py --patterns P1,P2,P3"""
import argparse, os, re
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--patterns", default="P1,P2,P3"); a = ap.parse_args()
P = pd.concat([pd.read_csv(os.path.join("experiment_results", "step5", p, "placements.csv"), encoding="utf-8-sig")
               for p in a.patterns.split(",")])
P = P[P.Method.str.contains(r"\((원형 R|경로손실 지수)")]
m = P.groupby("Method").Pred_Cover.mean().sort_values(ascending=False)
print(m.round(2).to_string())
pick = []
for algo in ("GA-연속그룹 v3 (", "GA-연속그룹 (도로변+교차로, ", "Greedy-교차로 ("):
    for kind in ("원형 R", "경로손실 지수"):
        c = m[[i for i in m.index if i.startswith(algo + kind)]]
        if len(c):
            pick.append(c.index[0])
print("\n선택:", pick)
print("\n--methods \"" + ",".join(pick) + "\"")
