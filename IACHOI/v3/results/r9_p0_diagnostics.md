# R9 P0 跨组共变诊断（GLF-Net 前置否证检查）

- 预注册门槛: GO to GLF-Net iff on >=2 of the 3 future-block tests: AUC(lowrank,primary)-AUC(persistence)>=0.03 AND acc delta>=0.02 AND AUC(lowrank)-AUC(rank0)>=0.01; otherwise STOP (R9 P0)
- 主配置: {'rank': 8, 'dyn': 'var1', 'window': 'recent'}

## T1 切换同步

| 场域 | 同步计数 | 同步 lift | p(循环平移) | p(时间块置换) | 事件数 | 序列数 |
|------|---------|-----------|-------------|---------------|--------|--------|
| t1_switch_dense | 6288.0 | 1.5748 | 0.005 | 0.005 | 488 | 155 |
| t1_switch_era1 | 12172.0 | 1.2073 | 0.01 | 0.01 | 966 | 520 |

## T2 残差协方差（AR1 后）

| 场域 | top特征值 | mean|rho| | 参与比 | p(top) | 日期去均值后p |
|------|-----------|-----------|--------|--------|---------------|
| t2_residual_cov_dense | 16.64155 | 0.09739 | 31.14545 | 0.005 | 0.005 |
| t2_residual_cov_era1 | 34.03692 | 0.04273 | 56.9286 | 0.01 | 0.01 |

## T3 低秩因子未来块验证（主配置 r8/var1/recent）

| 块 | AUC | acc | score | 15-46d acc | dAUC vs pers | dacc vs pers | dAUC vs rank0 |
|----|-----|-----|-------|------------|--------------|--------------|----------------|
| era1_block | 0.63476 | 0.6256 | 55.0562 | 0.56298 | -0.006 | -0.0149 | 0.0709 |
| alike_block | 0.56353 | 0.5653 | 53.8111 | 0.51102 | -0.0738 | -0.0957 | -0.0403 |
| feb_block | 0.53757 | 0.5373 | 52.6148 | 0.53785 | -0.1488 | -0.1384 | -0.0768 |

同窗冻结头对照（同网格行）：

| 模型 | AUC | acc | score | 15-46d acc |
|------|-----|-----|-------|------------|
| gbdt | 0.7194 | 0.693 | 62.2727 | 0.65788 |
| tm-v2-st | 0.73362 | 0.6825 | 62.4822 | 0.63357 |
| mv2-v2-st | 0.73339 | 0.6813 | 62.883 | 0.63337 |
| jointrank | 0.73009 | 0.673 | 61.2717 | 0.60041 |
| lowrank_primary | 0.56353 | 0.5653 | 55.527 | 0.51102 |

## T4 GBDT 残差因子检验

```json
{
 "window_rows": 6655,
 "dates": 44,
 "nodes": 155,
 "residual_var": 0.2375,
 "gbdt_score_if_available": null,
 "raw": {
  "top_eig": 46.28612,
  "p_top_eig": 0.00333,
  "mean_abs_offdiag": 0.29291,
  "null_top_eig": {
   "mean": 35.88735,
   "p95": 38.36351
  },
  "draws": 299
 },
 "twoway_demeaned": {
  "top_eig": 43.84188,
  "p_top_eig": 0.00333,
  "mean_abs_offdiag": 0.30286,
  "null_top_eig": {
   "mean": 37.67928,
   "p95": 40.42525
  },
  "draws": 299
 }
}
```

## 结论: gate go = **False**
