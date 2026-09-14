# R1320 report — strict nested validation (outer fold 0)

Repo SHA `bb6b96f`. `scripts/strict_selector_validation.py --outer-fold 0`.

Protocol (honest, no outer labels anywhere in training/selection):
* outer fold 0 = 16 eval wells; 64 outer-train wells;
* clean GBM retrained with internal 4-fold cross-fit on the 64 wells (using
  their own fold ids) → internal OOF gate/reg;
* selector (Δ regression, F1-GBM features = gate, reg, log-distance-to-bound,
  plus label-free curves GR/DEN/AC/CNL/RT/RXO) trained on the internal OOF;
* baseline gate threshold chosen on the internal OOF only;
* GBM retrained on all 64 wells → outer-eval predictions; score computed with
  the outer labels only at the end.

## Result (GBM-only base, fully retrained)

| target | outer baseline | outer selector | Δ | oracle2 |
|---|---|---|---|---|
| POR  | 0.7629 | 0.7639 | +0.0010 | 0.7850 |
| PERM | 0.8996 | 0.9009 | +0.0013 | 0.9390 |
| SW   | 0.7630 | 0.7634 | +0.0004 | 0.7887 |
| **total (×100)** | **81.075** | **81.167** | **+0.092** | **84.020** |

## Verdict

The strict gain (**+0.092**) is below the plan's 0.1 stop threshold, and the
quick-screen +0.13 did not survive honest validation (part of it was the usual
fold optimism). The selector recovers only ~3% of the +2.95 two-candidate
oracle on this outer fold.

**Decision (per plan stop conditions): stop expanding this lever.** Do not run
the full 5-fold (R1340) and do not build the multi-candidate selector (R1330)
on the current features, because the binding constraint is not the selector
capacity — it is that neither the gate decision nor continuous regression can
be predicted better from the available inputs. This is consistent with Phase A
(perfect gate +2.68, perfect reg +11.33) and Phase C (per-well params are not
input-predictable).

Recommendation: if the selector idea is revisited, the only variant with real
headroom is **multi-candidate** (oracle 87.9, driven by Time-MoE's SW
advantage), but it still cannot reach 90 and the 2-way honest test suggests the
learnable fraction is small. Higher ROI remains a stronger boundary/regression
model, not a post-hoc selector.
