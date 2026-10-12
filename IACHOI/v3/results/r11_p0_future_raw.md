# R11 P0 全时域未来 raw 审计

- 规则核查：UNRESOLVED（official materials (10 screenshots / facts / data guide) describe the test raw as provided and target the hidden labels in the anti-cheating clause; no explicit permission or prohibition for post-target raw covariates）→ 只做研究，不制作正式提交包
- 运行：547.3s（CPU 特征 + GPU XGB；单卡 4060）

## 原点 2026-01-13（6655 行，423 个未来块特征）

| 可见性 | score | acc | sMAE | lMAE | 1-7d | 15-46d |
|--------|-------|-----|------|------|------|--------|
| origin | 63.0858 | 0.699 | 1.5621 | 23.9825 | 0.8667 | 0.6581 |
| target | 61.1906 | 0.6799 | 1.6446 | 24.0227 | 0.8724 | 0.6311 |
| pm14 | 62.1406 | 0.6909 | 1.6129 | 23.9894 | 0.8695 | 0.6439 |
| full | 62.3787 | 0.689 | 1.574 | 23.9631 | 0.8714 | 0.6426 |

负控制（full 可见性同配方）：

| 控制 | score | acc | 15-46d |
|------|-------|-----|--------|
| perm_rows | 62.07 | 0.6936 | 0.6498 |
| reverse | 62.1745 | 0.6953 | 0.6544 |
| perm_series | 62.9966 | 0.6945 | 0.6519 |

bootstrap Δ（行级 300 次）：
- full_vs_target: mean 0.8565 CI [0.3716, 1.3657]
- ctrl_perm_rows_vs_target: mean 0.9469 CI [0.5416, 1.3932]
- ctrl_reverse_vs_target: mean 0.9398 CI [0.3898, 1.4921]
- ctrl_perm_series_vs_target: mean 1.6799 CI [1.1021, 2.2188]

## 原点 2026-01-27（4855 行，423 个未来块特征）

| 可见性 | score | acc | sMAE | lMAE | 1-7d | 15-46d |
|--------|-------|-----|------|------|------|--------|
| target | 63.3969 | 0.6789 | 1.3871 | 24.2634 | 0.8095 | 0.6312 |
| full | 63.3808 | 0.683 | 1.4168 | 24.2429 | 0.8086 | 0.637 |

bootstrap Δ（行级 300 次）：
- full_vs_target: mean -0.0583 CI [-0.5252, 0.4861]

## 预注册门槛

- GO = **False**；full 62.3787 vs 门槛 65.88（Mantis 62.883）；15-46d Δ=0.0115；次块不坍塌=True
- 理由：['score 62.3787 < 65.88', '15-46d delta 0.0115 < +0.05']
