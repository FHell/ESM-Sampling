#!/bin/bash
# H109: reads the first 64 products, prints their asymmetry, writes the next 160 vectors. A minute.   bash campaigns/H109/ask.sh
W=/p/tmp/hellmann/esm/runs/H109/widths; exec env OPENBLAS_NUM_THREADS=4 nice -n 19 /p/projects/coen/esm/env/venv/bin/python -I theory/scripts/check_large_law.py $W/head $W/net.f64 $W/law.f64 r=4.8763e-5 beta=0.03239384615384615 wide=25 few=64+160 got=$W/Y1 ask=$W/V2
