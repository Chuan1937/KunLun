"""Global constants for the AWRPSI boiler scaling early-warning task.

Every quantity that defines the task contract (sensor order, sampling rate,
observation window, forecast horizon) lives here so that training and
inference can never drift apart.
"""

from __future__ import annotations

# --- sensor channels -------------------------------------------------------
# Order matters: it is the column order of every training / test CSV.
FEATURES: list[str] = [
    "RQDQLL",   # 1  natural gas flow                       m3/h
    "FEP",      # 2  feed-water pump inlet pressure         MPa
    "ETT",      # 3  feed-water pump inlet temperature      degC
    "BOPP",     # 4  feed-water pump outlet pressure        MPa
    "FWF",      # 5  feed-water flow                         t/h
    "DLDRKWD",  # 6  convection surface inlet temperature   degC
    "DLDCKWD",  # 7  convection surface outlet temperature  degC
    "FSDRKYL",  # 8  radiation surface inlet pressure       MPa
    "FSDCKYL",  # 9  radiation surface outlet pressure      MPa
    "FSDCKGW",  # 10 radiation-section tube-wall temperature degC
    "BFP",      # 11 furnace pressure                       MPa
    "FLL",      # 12 steam separator level                  mm
    "DJFDQKD",  # 13 level control valve opening            %
    "GRQRKYL",  # 14 superheater inlet pressure            MPa
    "GRQCKYL",  # 15 superheater outlet pressure           MPa
    "OPP",      # 16 boiler outlet steam pressure           MPa
    "POT",      # 17 boiler outlet steam temperature        degC
    "SOD",      # 18 outlet steam dryness                   %
    "TZKZQGRD", # 19 outlet steam superheat                 degC
    "IAT",      # 20 blower inlet air temperature           degC
    "SET",      # 21 flue gas temperature                   degC
]

N_FEATURES = len(FEATURES)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURES)}

# --- time base -------------------------------------------------------------
SAMPLE_MINUTES = 5
ROWS_PER_HOUR = 60 // SAMPLE_MINUTES  # 12

#: Length of one observation slice, in rows.  Matches the released test set
#: exactly (510 files x 1152 rows = 96 h of 5-minute samples).
WINDOW_ROWS = 1152
WINDOW_HOURS = WINDOW_ROWS * SAMPLE_MINUTES // 60  # 96

#: Positive label definition: a fault occurs in (t_end, t_end + 24 h].
HORIZON_HOURS = 24
HORIZON_ROWS = HORIZON_HOURS * ROWS_PER_HOUR  # 288

#: Slice start stride used when materialising training windows.  The test
#: slices are spread roughly one per six device-days; a 1 h stride gives far
#: denser coverage of the decision boundary without inflating the effective
#: number of independent fault events (there are only a handful).
TRAIN_STRIDE_ROWS = ROWS_PER_HOUR  # 12

#: Number of trailing hours of a window that form the "recent" block used as
#: the reference level for regime-shift features.
BASELINE_HOURS = WINDOW_HOURS // 2  # first 48 h of the window
BASELINE_OFFSET_ROWS = WINDOW_ROWS - BASELINE_HOURS * ROWS_PER_HOUR  # 576

# --- cross-validation ------------------------------------------------------
#: Devices that own at least one annotated fault.  Grouping the folds by
#: device keeps every fault event inside a single fold, which is the only
#: honest way to estimate generalisation with so few events.
SEED = 20260926
