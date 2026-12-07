# C - Daily nutrition tracking

Component workspace and implementation for reference targets, confirmed intake records and menu access.

## Implemented scope

- Sourced, editable reference targets from profile and goal inputs.
- Confirmed consumption fractions, meal/snack records, daily totals, and remaining goals.
- Corrections without double-counting, incomplete-log flags, and explicit unknown nutrients.
- Gordon menus by America/Chicago date and selected breakfast/lunch/dinner, with dated caches and normalized nutrient units.
- Existing tests for target calculations, date rollover, meal-specific caching, and record updates.

## Interface
Input: component B nutrient estimates, confirmed consumption, manual records and user profile/goals.
Output: daily totals, remaining targets/bounds and validated Gordon menu data for component D.

Generic meal-photo estimates are independent of Gordon menu recipes. Reusable C implementations live here in `targets.py`, `tracker.py`, and `menu.py`; shared dataset preparation and nutrition evaluation live in [src](../src/README.md). Profiles, food logs and private identity mappings must stay outside this public repository.

In the [final B18 notebook](../final/Final_results_with_Pipeline_demo.ipynb), C receives the selected B18 whole-plate prediction, or B11 when food review is explicitly skipped. It applies `CONSUMED_FRACTION` once during aggregation. The demo constructs `DailyTargets` from `DEMO_TARGETS` and optionally adds an example breakfast; profile-based calculation is available separately through this package. C's normalized menu and daily summary feed D via `plan_from_component_c`. See the [final architecture](../docs/architecture.md).

## Implemented behavior

- `calculate_reference_targets` supports generally healthy adults age 19+ using the 2023 DRI EER equations, adult carbohydrate/fat AMDRs, and a 0.8 g/kg protein starting value. Goal-specific energy adjustments, exercise protein factors, and final target overrides are explicit user-confirmed inputs.
- `DailyTracker` stores private records in a caller-selected SQLite file. Confirmed fractions are applied during aggregation; reusing an entry ID replaces the earlier version, so corrections do not double-count.
- Daily boundaries use `America/Chicago`. Missing core nutrients produce `None`, an `incomplete_log` flag, and a separate known subtotal instead of silently treating unknown values as zero.
- `GordonMenuClient` requests a selected breakfast/lunch/dinner and date from Nutrislice, keeps meal/date-specific timestamped caches, normalizes kcal/g fields, and marks incomplete foods as unavailable for complete planning.

These values are planning references, not medical advice. Pregnancy, breastfeeding, people under 19, and clinical nutrition needs require a different workflow.

## Minimal example

```python
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from C_daily_tracking import DailyTracker, IntakeEntry, Profile, calculate_reference_targets

targets = calculate_reference_targets(Profile(30, 180, 80, "male", "active"))
tracker = DailyTracker(Path.home() / ".food-nutrition" / "intake.sqlite3")
tracker.upsert(IntakeEntry(
    entry_id="photo-2026-11-22-lunch",
    consumed_at=datetime.now(ZoneInfo("America/Chicago")),
    meal="lunch",
    nutrients={"energy_kcal": 600, "protein_g": 30, "carbohydrate_g": 80, "fat_g": 20},
    consumed_fraction=0.75,
    source="component-b",
))
print(tracker.daily_summary(datetime.now(ZoneInfo("America/Chicago")).date(), targets))
```

Run the dependency-free tests from the repository root:

```bash
python -m unittest discover -s tests -p 'test_daily_tracking.py' -v
python -m unittest discover -s tests -p 'test_cd_integration.py' -v
```

The default Gordon endpoint is `https://wisc-housingdining.api.nutrislice.com`. Live menu availability remains an external dependency; automated tests use injected fixtures and do not contact it.
