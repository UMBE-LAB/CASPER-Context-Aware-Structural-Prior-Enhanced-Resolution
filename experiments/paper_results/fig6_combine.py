"""Stack the case-study spatial maps (06_case_studies.png) above the station time-series
(07_station_timeseries.png) into a single Figure 7. The station strip is resized to EXACTLY the maps'
width so the two blocks are the same width (no side padding)."""
import os
from pathlib import Path
from PIL import Image

FIG = Path(os.environ.get("CASPER_PROJECT_ROOT", ".")) / "figures"
maps = Image.open(FIG / "06_case_studies.png").convert("RGB")
sts = Image.open(FIG / "07_station_timeseries.png").convert("RGB")

# resize the station strip to the maps' width, preserving its aspect ratio
if sts.width != maps.width:
    h = round(sts.height * maps.width / sts.width)
    sts = sts.resize((maps.width, h), Image.LANCZOS)

GAP = 20
out = Image.new("RGB", (maps.width, maps.height + GAP + sts.height), "white")
out.paste(maps, (0, 0))
out.paste(sts, (0, maps.height + GAP))
p = FIG / "07_case_studies_full.png"
out.save(p)
print(f"wrote {p}  ({out.width}x{out.height})")
