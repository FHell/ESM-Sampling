"""dlr.nc of PyPSA-Eur's rule build_line_rating, by its own function, with the weather read once into memory.

The rule leaves the cutout on disk: for the 8 238 overhead lines that is a graph of millions of small reads, hours on one
core. Same formulas, same numbers, with one exception: north of 65 degrees everything of the satellite's (sunshine and the
sun's position) is missing, and the rule leaves the ratings of 138 lines in NO, SE, FI empty (most for the whole year).
Only these get a value here: the sun's position by atlite's own formula, as the cutout was made, and the sunshine of the
nearest cell to the south that has a value. Usage, from the root of the PyPSA-Eur clone, with its environment:
    python .../sectors/data/line_rating.py BASE.nc CUTOUT.nc YEAR OUT.nc [check=N: also N lines the rule's way, compared] [days=N: a test on N days]
"""
import sys, time
import numpy as np, pandas as pd, pypsa

sys.path.insert(0, ".")
from atlite.pv.solar_position import SolarPosition
from scripts._helpers import load_cutout
from scripts.build_line_rating import calculate_line_rating

base, cut, year, out = sys.argv[1:5]
check = int(next((a[6:] for a in sys.argv[5:] if a.startswith("check=")), 0))
n = pypsa.Network(base)
hours = pd.date_range(f"{year}-01-01", f"{int(year) + 1}-01-01", freq="h", inclusive="left")
days = int(next((a[5:] for a in sys.argv[5:] if a.startswith("days=")), 0))
hours = hours[4000 : 4000 + 24 * days] if days else hours      # a test on some days of June
lazy = load_cutout(cut, time=hours)
t = time.time()
need = ["temperature", "wnd100m", "wnd_azimuth", "height", "influx_direct", "influx_diffuse", "influx_toa", "albedo", "solar_altitude", "solar_azimuth", "roughness"]
held = load_cutout(cut, time=hours)
held.data = held.data[[v for v in need if v in held.data]].load()
print(f"read {held.data.nbytes / 1e9:.1f} GB in {time.time() - t:.0f} s", flush=True)
sun = [v for v in ("influx_direct", "influx_diffuse", "influx_toa", "albedo") if v in held.data]
full = held.data.copy()
for v in sun:
    a = held.data[v]
    axis = a.get_axis_num("y")
    x = np.moveaxis(a.values.copy(), axis, 0)
    x = x if a.y[0] < a.y[-1] else x[::-1]      # from south to north
    for i in range(1, len(x)):
        x[i] = np.where(np.isnan(x[i]), x[i - 1], x[i])
    x = x if a.y[0] < a.y[-1] else x[::-1]
    full[v] = (a.dims, np.moveaxis(x, 0, axis))
    gap = np.isnan(a.values).any(axis=tuple(k for k in range(a.ndim) if k != axis))
    print(f"{v}: missing somewhere at latitudes {a.y.values[gap].min() if gap.any() else '-'} to {a.y.values[gap].max() if gap.any() else '-'}", flush=True)
d = held.data[["temperature"]]
print("latitude and longitude of the file missing in", int(np.isnan(d.lat.values).sum()), "and", int(np.isnan(d.lon.values).sum()), "places; where not, off the grid's by at most", float(np.nanmax(np.abs(d.lat - d.y))), float(np.nanmax(np.abs(d.lon - d.x))), flush=True)
place = SolarPosition(d.assign_coords(lat=d.y, lon=d.x), time_shift="0h")      # the grid's own: the file's are missing in the north too
for v in ("solar_altitude", "solar_azimuth"):
    a = held.data[v]
    b = place[v[6:]].transpose(*a.dims).values
    off = np.abs(np.angle(np.exp(1j * (b - a.values))))
    assert not np.isnan(b).any(), f"{v}: the formula leaves gaps"
    low = np.nanquantile(off, 0.999)
    assert low < 1e-3, f"{v} by the formula is off by {low}"
    full[v] = (a.dims, np.where(np.isnan(a.values), b, a.values))
    print(f"{v}: by the formula where missing; where not, off by at most {np.nanmax(off):.1e}", flush=True)
if check:
    m = n.copy()
    m.remove("Line", m.lines.index[~m.lines.underground.astype(bool)][check:])
    a, b = (calculate_line_rating(m, c, False, {}) for c in (lazy, held))
    print(f"{check} lines: largest relative difference {float(np.max(np.abs(a.values / b.values - 1))):.1e}", flush=True)
t = time.time()
ways = dict(scheduler="threads", num_workers=4)
plain = calculate_line_rating(n, held, False, ways)
held.data = full
rating = calculate_line_rating(n, held, False, ways)
empty = np.isnan(plain.values)
other = plain.values[~empty] != rating.values[~empty]      # a line takes the lowest of its cells, and the rule skips cells without sunshine: these stay as the rule has them
print(f"kept as the rule has them although a cell was filled: {other.mean():.3%} of the values, at most {float(np.max(1 - rating.values[~empty] / plain.values[~empty])):.1%} higher than with it", flush=True)
rating = plain.where(~empty, rating)
assert np.array_equal(plain.values[~empty], rating.values[~empty]), "values the rule has were changed"
left = np.isnan(rating.values)
assert not left.any(), f"ratings still missing: {int(left.any(axis=1).sum())} lines, {left.mean():.3%}"
print(f"{int(empty.any(axis=1).sum())} lines had gaps, {empty.mean():.2%} of all values, filled; their mean rating {rating.values[empty].mean():.0f} MW, smallest {rating.values[empty].min():.0f}", flush=True)
rating.to_netcdf(out)
print(f"all lines in {time.time() - t:.0f} s", flush=True)
