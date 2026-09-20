# R47: external-prior / foundation-model reconnaissance

Goal: find an external labeled signal source (public well-log dataset with
depth-level POR / PERM / SW plus matching curves) to pretrain or augment the
RPPWLC models, since all local structural levers are exhausted.

## Internet
General egress works (github.com, api.github.com, pypi.org reachable).
HuggingFace still requires `HF_ENDPOINT=https://hf-mirror.com`.

## Datasets surveyed

| Dataset | Curves | Targets | Depth-level POR/PERM/SW | Access | Usable |
|---|---|---|---|---|---|
| IEEE DataPort "Logging Reservoir parameter prediction" | GR, DEN, NPHI, RES, sonic | shale vol, porosity, fluid saturation | yes (same task) | **login required** | blocked |
| FORCE 2020 (petrodb parquet) | GR, RHOB, NPHI, RES, sonic | lithofacies only | no | open | no |
| Volve (Equinor) | full suite | production, some petro | partial, not harmonized | open | marginal |
| Espirito Santo (Zenodo, 114 MB) | DT, CALI, RESD, RHOB, GR, SP, NPHI, PEF | TOC / Rock-Eval (not POR/PERM/SW) | no | open | no |
| OIL-002 sample (HF, CC-BY-NC) | 12 synthetic channels | interval-level POR/PERM/Sw (501 rows), per-row labels only lithology/net-pay | no per-row targets | open | no |
| Kansas Geological Survey (Kaggle) | RES, SP, GR, RHOB, NPHI | density/neutron porosity only | no permeability/saturation | open | no |
| ODP worldwide logs (NOAA) | conductivity, density, porosity, resistivity | no PERM/SW | no | open | no |

## Conclusion
No openly available dataset provides depth-level POR + PERM + SW with the same
curve suite; the single exact-match dataset is behind a login. External
pretraining is therefore **blocked on data access**, not on method. If access to
the IEEE dataset (or an equivalent labeled corpus) can be provided, the pipeline
to attempt is: harmonize curves/units -> pretrain the TimeMoE trunk / an MLP ->
fine-tune on RPPWLC -> re-run the S2d seed-averaged ensemble.

## Status of the local search
Exhausted this session: context scales (ext4), context/TTA seeds, dedicated
gates (LGBM/CatBoost/XGB), explicit physics features, TimeMoE windows, alternative
base learners (LightGBM/CatBoost/TabM), transductive self-training. All negative
or negligible. Robust best remains **candidate_S2d: OOF +0.6488 (est LB ~83.27)**.
