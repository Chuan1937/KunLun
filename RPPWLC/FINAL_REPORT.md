# RPPWLC Final Report

## A. Data
- Train wells: 80, Train rows: 730,268
- Test wells: 10, Test rows: 95,948
- Features: 267 (multi-scale rolling + well normalization)
- Depth range: ~1860-2430m, sample interval: 0.1m

## B. Constant Baseline (E000)
| Metric | Score |
|--------|-------|
| Acc_POR | 0.0832 |
| Acc_PERM | 0.9378 |
| Acc_SW | 0.8074 |
| **Total_Score** | **70.49** |

## C. Experiments
| Experiment | Model | Total_Score |
|-----------|-------|-------------|
| E000_constant | POR=0.1, PERM=0.01, SW=99.9 | 70.49 |
| E001_cat_direct | CatBoost direct regression | 51.91 |
| E002_cat_gate | CatBoost gated (cls+reg) | **82.52** |
| E003_xgb_gate | XGBoost gated (cls+reg) | **82.62** |

## D. Best Model: E003_xgb_gate
- XGBoost with gate classifiers (boundary detection) + conditional regression
- Gate: binary classifier identifies POR=0.1 / PERM=0.01 / SW=99.9 boundary samples
- Regressor: trained on non-boundary samples, predicts continuous values
- Final: gate probability > threshold → snap to boundary value, else use regression

### Per-Target OOF (E003)
| Target | Accuracy |
|--------|----------|
| Acc_POR | 0.7754 |
| Acc_PERM | 0.9327 |
| Acc_SW | 0.7633 |

## E. Gate Thresholds
- Default threshold 0.5 used (gate probability distribution peaks at ~0.67)
- ~68% of samples are boundary-labeled in training data

## F. Submission Files
- `outputs/best/result.json` - Official JSON (95,948 predictions, 10 wells)
- `outputs/best/result.zip` - Submission zip
- `outputs/best/submission_code.zip` - Independent inference package

## G. Validation
- JSON schema: PASSED
- Depth alignment: PASSED (all 10 wells)
- Value finiteness: PASSED
- PERM > 0: PASSED
- Reproduction test: PASSED (max_diff = 0.0000000000 for all targets)

## H. Recommendation
**Submit `outputs/best/result.zip`** (E003_xgb_gate, Total_Score=82.62)
