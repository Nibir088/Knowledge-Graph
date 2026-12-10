"""Tasks, splits and constants. Edit here, not in the modules."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    name: str
    column: str                      # WRLU column holding the label
    classes: tuple[str, ...]         # model classes, in this order
    remap: dict = field(default_factory=dict)   # raw value -> class (raw values not in classes/remap: no label)

    def label(self, raw):
        """Raw WRLU values -> class index (-1 = no label for this task)."""
        import pandas as pd
        s = pd.Series(raw).astype("string").map(lambda v: self.remap.get(v, v))
        idx = {c: i for i, c in enumerate(self.classes)}
        return s.map(idx).fillna(-1).astype(int).values


TASKS = {
    # lead task: binary, positive class = fallow. Dry Ag and SubIRR fields carry no label for this task.
    "fallow": Task("fallow", "LU_Group", ("Active IR", "Idle/Fallow")),
    "irrigation": Task("irrigation", "IRR_Method", ("Flood", "Sprinkler", "Pivot", "Drip", "Sub-irrigated", "None"),
                       {"Wheel": "Sprinkler", "Dry Crop": "None"}),
    "crop": Task("crop", "CropGroup", ("Hay/Turf", "Pasture Land", "Fallow/Idle", "Orchard", "Field Crops",
                                       "Grain/Seeds", "Garden", "Small Fruit")),
}

AG_FILTER = ("Landuse", "Agricultural")      # fields used at all
YEARS = (2021, 2022, 2023, 2024, 2025)
TRAIN_YEARS, VAL_YEARS, TEST_YEARS = (2021, 2022, 2023), (2024,), (2025,)
HUC8_SPLIT = (0.6, 0.2, 0.2)                 # train / validation / test share of HUC8s (by a stable hash)
PREV_IOU = 0.9                               # previous_year edge counts as "same field" from this IoU
COST = {1: 1.0, 2: 2.0, 3: 4.0}              # check cost by tier
UNCERTAIN_BINARY = (0.3, 0.7)                # agent episodes: base p0 in this band (binary) ...
UNCERTAIN_MARGIN = 0.3                       # ... or top-class margin below this (multi-class)
INACTIVE_STATUS = {"Lapsed", "Abandoned", "Withdrawn", "Forfeited", "Terminated", "Rejected", "Expired"}
SURFACE_TYPES = {"Surface", "Rediversion", "Spring", "Drain", "Point to Point"}
WELL_TYPES = {"Underground"}
SEED = 0
