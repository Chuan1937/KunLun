# R13 P0 标签 regime 漂移诊断（短长段边界）

- 配对序列 120（28 组×5 指标）；运行 22.0s（CPU）

## A 配对短率（jul_sep → jan_feb）

- 均值 0.5504 → 0.408，Δ -0.1424（CI [-0.2124, -0.0743]，正比例 0.325，符号 p=1.0）

## B 固定效应 log-odds drift

- era 系数 -0.5337（bootstrap CI [-0.922, -0.2573]，条件随机化 p2s=0.0328（lower=0.0164））

## C 跨时代条件预测漂移（AUC / ECE / 斜率 / worst-group）

- jul_sep->jul_sep: AUC 0.9675 / ECE 0.0891 / slope 1.1088 / worst-group gap 0.12
- jul_sep->jan_feb: AUC 0.9154 / ECE 0.1316 / slope 0.7007 / worst-group gap 0.36
- jan_feb->jul_sep: AUC 0.9627 / ECE 0.0708 / slope 1.0068 / worst-group gap 0.0889
- jan_feb->jan_feb: AUC 0.9159 / ECE 0.0902 / slope 1.0511 / worst-group gap 0.34

## D 域分解（边界 vs 端点）

- jul_sep: P(short) 0.5806 / P(44|long) 0.0401 / P(45|long) 0.0256
- jan_feb: P(short) 0.408 / P(44|long) 0.0372 / P(45|long) 0.1061

- 时代可辨识性：仅用 short 指示 0.4137 vs 仅用 cap45（给定 long） 0.5402
- 短态转移：{'jan_feb': {'n': 6000, 'p_short_next_given_short': 0.9155, 'p_short_next_given_long': 0.063}, 'jul_sep': {'n': 2750, 'p_short_next_given_short': 0.9696, 'p_short_next_given_long': 0.0513}}

## 漂移判定（P0 漂移部分）

- stable_direction=True；跨时代 AUC 下降 0.0521；GO to the P1 gate requires stable drift AND the XGB emphasis experiment to beat the frozen baseline by +3; the XGB part is in r13_adapt.json
