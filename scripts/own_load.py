#!/usr/bin/env python3
"""A weather file whose demand has the irregularity of the network's own year.

The temperature model of the demand (`load_model_fit` in prepare_data.py) is a least-squares fit, so its years are too smooth:
the highest hours are missing, and with them the hours that pay for units that run rarely. Here, per node and hour,

    demand of year y = model of year y + (own demand of the own year - model of the own year),

the difference taken from a day of the same weekday at most three days away in the calendar (at the ends of the year up to six,
so as to stay in it), cut at zero. The own year is then the network's own demand exactly. All years share one difference.
--shift DAYS (a multiple of 7) takes it from that many days later instead, for the question how much depends on where in the
season the own year's irregularity happens to fall; days beyond the ends of the own year go back by whole weeks into it. The own
year is then no longer the network's own demand.

    uv run python scripts/own_load.py --weather data/processed/model40_power.h5 --own data/processed/model40_series.h5 --out OUT.h5

--weather: any file of prepare_data.py or prepare_era5.py that has the own year; --own: the network's own series of one year at the
same nodes (prepare_data.py --pypsa-series). Only weather/load is changed: the limits of the capacities, which prepare_data.py
takes from the peak demand, stay those of --weather.
"""
import argparse
import datetime as dt
import os
import shutil

import h5py
import numpy as np


def own_days(year, own, shift=0):
    """for every day of `year` without 29 February (0 to 364) the day of the year `own` whose difference it gets"""
    first, out = dt.date(own, 1, 1), []
    for k in range(365):
        base = first + dt.timedelta(days=k + (own % 4 == 0 and k > 58))          # the same day and month in the own year
        day = dt.date(year, base.month, base.day)
        s = (day.weekday() - base.weekday() + 3) % 7 - 3
        d = base + dt.timedelta(days=s + shift)
        while d.year != own:
            d += dt.timedelta(days=7 if d.year < own else -7)
        i = (d - first).days
        if own % 4 == 0 and i >= 59:                                             # 29 February is not in the files
            i = max(i - 1, 58)
        out.append(i)
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weather", required=True)
    p.add_argument("--own", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shift", type=int, default=0, help="days, a multiple of 7")
    a = p.parse_args()
    assert a.shift % 7 == 0, "the shift must keep the weekday"
    with h5py.File(a.weather) as f, h5py.File(a.own) as g:
        assert list(f["network/nodes"][()]) == list(g["network/nodes"][()]), "other nodes"
        assert np.allclose(f["network/mean_load"][()], g["network/mean_load"][()]), "another mean demand"
        years, own_years = [int(y) for y in f.attrs["years"]], [int(y) for y in g.attrs["years"]]
        assert len(own_years) == 1 and own_years[0] in years, f"the own year {own_years} is not in the weather file"
        assert np.array_equal(f["weather/load/nodes"][()], g["weather/load/nodes"][()])
        own = own_years[0]
        model, real = f["weather/load/data"][()], g["weather/load/data"][()][0]
    assert model.shape[1:] == real.shape and real.shape[0] == 8760, f"{model.shape}, {real.shape}"
    base = model[years.index(own)].astype(np.float64)
    extra = (real - base).reshape(365, 24, -1)
    new = np.empty_like(model)
    for i, y in enumerate(years):
        new[i] = np.maximum(model[i] + extra[own_days(y, own, a.shift)].reshape(8760, -1), 0.0)
    worst = np.abs(new[years.index(own)] - real).max()
    assert a.shift or worst <= 1e-3 * real.max(), f"the own year is off by {worst}"
    tmp = a.out + ".tmp"
    shutil.copyfile(a.weather, tmp)
    with h5py.File(tmp, "r+") as f:
        f["weather/load/data"][...] = new
        f.attrs["load_source"] = f"model of the demand + (own demand - model) of {own}, {os.path.basename(a.own)}, scripts/own_load.py" + (f", taken {a.shift} days later" if a.shift else "")
    os.replace(tmp, a.out)
    s0, s1 = model.sum(2), new.sum(2)
    print(f"own year {own}: off by at most {worst:.1e} MW; cut at zero in {100 * np.mean(new == 0):.4f} % of all numbers")
    print("year  highest hour before, after, GW | mean before, after | hours of the difference moved, days")
    for i, y in enumerate(years):
        d = own_days(y, own, a.shift) - np.arange(365)
        print(f"{y}  {s0[i].max() / 1e3:6.1f} {s1[i].max() / 1e3:6.1f} | {s0[i].mean() / 1e3:6.2f} {s1[i].mean() / 1e3:6.2f} | {d.min()} to {d.max()}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
