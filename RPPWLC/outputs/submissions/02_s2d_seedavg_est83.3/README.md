# 提交 02 — S2d 种子平均集成（估 83.3）

在 82.62 门控回归基线上做目标级替换：
- POR = 4 个 TabPFN v2 扩展上下文（0.5–100 m）抽样的均值
- SW  = 0.7·mean(TimeMoE 种子 26/42/123/2024) + 0.3·mean(TabPFN 4 抽样)（对数空间）
- PERM= 0.4·GBM + 0.6·TabPFN（log10 空间）
- 门控沿用 GBM，阈值 POR=0.185 / PERM=0.380 / SW=0.100

- `result.zip` — 提交结果（`result.json`，10 井 / 95,948 行）。
- `submission_code.zip` — 独立推理包（含 `predict.py`、`artifacts/`、README、requirements）。

验证：本地 OOF 相对 82.62 管线 **+0.6488**（gated POR .7687 / SW .7518 / PERM .8995），
按偏移 +2.41 估线上 **≈83.27**。

运行：
```bash
pip install -r requirements.txt
python predict.py --data_dir ./data/test --output ./result.json
```
说明：TabPFN 权重受许可限制且需 GPU，TimeMoE 需训练权重，故其测试预测以
`artifacts/*.npz` 随包提供；`predict.py` 执行与提交完全一致的最终组装，
已验证可逐值复现 `result.zip`（max diff 0.0）。
