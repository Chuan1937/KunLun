# 标签生成机制复现搜索（密集期 2026-01/02）

| 定义（注入通道/变换/窗口/对齐） | 分段准确率 | ±3 | 精确 | 短段占比(真/估) |
|---|---|---|---|---|
| INJ_VOL_DAILY/levels/90d/centered | 0.6009 | 0.1513 | 0.0373 | 0.3982/0.0862 |
| INJ_VOL_DAILY/levels/180d/centered | 0.5956 | 0.1738 | 0.0406 | 0.4037/0.0911 |
| INJ_VOL_DAILY/levels/45d/trailing | 0.5939 | 0.2166 | 0.0494 | 0.3962/0.0968 |
| INJ_VOL_DAILY/diff/180d/trailing | 0.5895 | 0.1509 | 0.0267 | 0.3976/0.069 |
| INJ_VOL_DAILY/levels/90d/trailing | 0.5868 | 0.2203 | 0.0499 | 0.3982/0.1193 |
| INJ_VOL_DAILY/diff/90d/trailing | 0.5844 | 0.1688 | 0.033 | 0.3976/0.0835 |
| STEAM_INJ_PRES/levels/90d/centered | 0.5835 | 0.1452 | 0.0246 | 0.399/0.1603 |
| INJ_VOL_DAILY/levels/180d/trailing | 0.5819 | 0.1708 | 0.0405 | 0.3976/0.0961 |
| INJ_VOL_DAILY/diff/90d/centered | 0.5775 | 0.1384 | 0.0205 | 0.3987/0.0544 |
| INJ_VOL_DAILY/diff/45d/trailing | 0.5734 | 0.1592 | 0.0339 | 0.3965/0.0926 |
| STEAM_INJ_PRES/levels/90d/trailing | 0.5648 | 0.2197 | 0.049 | 0.3994/0.3306 |
| STEAM_INJ_PRES/diff/90d/trailing | 0.5523 | 0.2158 | 0.0409 | 0.3989/0.2929 |

（centered=对称窗，使用未来观测，仅诊断标签定义是否事后性质；trailing=因果可用。）

## 最佳因果定义在 F1/F2/F3 窗口

- F1 {'inj': 'INJ_VOL_DAILY', 'transform': 'levels', 'window': 45, 'center': False}: acc=0.5827 ±3=0.2591
- F1 {'inj': 'INJ_VOL_DAILY', 'transform': 'diff', 'window': 180, 'center': False}: acc=0.583 ±3=0.187
- F1 {'inj': 'INJ_VOL_DAILY', 'transform': 'levels', 'window': 90, 'center': False}: acc=0.5931 ±3=0.2717
- F2 {'inj': 'INJ_VOL_DAILY', 'transform': 'levels', 'window': 45, 'center': False}: acc=0.5029 ±3=0.21
- F2 {'inj': 'INJ_VOL_DAILY', 'transform': 'diff', 'window': 180, 'center': False}: acc=0.4643 ±3=0.1302
- F2 {'inj': 'INJ_VOL_DAILY', 'transform': 'levels', 'window': 90, 'center': False}: acc=0.4849 ±3=0.1999
- F3 {'inj': 'INJ_VOL_DAILY', 'transform': 'levels', 'window': 45, 'center': False}: acc=0.5799 ±3=0.2266
- F3 {'inj': 'INJ_VOL_DAILY', 'transform': 'diff', 'window': 180, 'center': False}: acc=0.5671 ±3=0.1525
- F3 {'inj': 'INJ_VOL_DAILY', 'transform': 'levels', 'window': 90, 'center': False}: acc=0.5744 ±3=0.2305

## 决策规则复核（重要澄清）

初看"长段常数 4 导致 lMAE≈25，换成 28 可 +2.6 分"，但完整扫描证明这是**误读**：
- 评分公式中短段 MAE 覆盖**全部真实短段行**（含被误判为长段的行）。把长常数
  从 4 调到 28 会让误判的短段行误差从 ~3 变成 ~27（F2 误判率 28.7%），短段
  扣分 ≈ 0.287×24 ≈ 6.9 分，远超长段 MAE 的收益。
- 完整扫描（F2/F3，阈值×长常数×短常数）：现有规则（thr=0.40、long=4、
  短段用回归头）在扫描族内已近最优（差距 ≤0.8 分，且常数短段均不如回归头）。
- 结论：**决策规则已充分优化；分数差距只能来自分类概率质量（AUC/acc）本身。**
