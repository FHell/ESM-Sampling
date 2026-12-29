"""NEXT_EXPERIMENTS X59, part 1: widths of the capacity step at daily and at hourly steps, in units of w, capacity by capacity.
  check_widths_two_steps.py DAILY.f64 DAILY.bin.txt HOURLY.f64 HOURLY.bin.txt      the laws from check_large_law.py, the names beside the curvatures. Capacities that only one of the two systems has are left out."""
import sys
import numpy as np
def law(f, names):
    k, keep = np.fromfile(f, np.int64, 2); D, w = np.fromfile(f, float, 2*k, offset=16).reshape(2, k); seen, out = {}, {}
    for j, l in enumerate(open(names)): key = tuple(l.split()); seen[key] = seen.get(key, 0)+1; out[key+(seen[key],)] = D[j]/w[j]
    return out
a, b = law(*sys.argv[1:3]), law(*sys.argv[3:5]); both = [z for z in a if z in b]; print(f"{len(a)} and {len(b)} capacities, {len(both)} in both"); x = np.log([b[z]/a[z] for z in both]); car = np.array([z[0] for z in both])
line = lambda n, x: print(f"  {n:8s} {len(x):4d}: hourly over daily, median {np.exp(np.median(x)):.2f}, 10 % and 90 % {np.exp(np.quantile(x, .1)):.2f} {np.exp(np.quantile(x, .9)):.2f}; within 1.5 {100*(abs(x) < np.log(1.5)).mean():.0f} %, within 2 {100*(abs(x) < np.log(2)).mean():.0f} %, daily more than twice too wide {100*(x < -np.log(2)).mean():.0f} %")
line('all', x)
for c in np.unique(car): line(c, x[car == c])
