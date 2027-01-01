# One whole weather year with all sectors: building the network

`carbon_management.nc`, the test object of `sectors/`, holds 168 of the 2 920 steps of its year. This folder builds a
network for a whole year with PyPSA-Eur, with what PyPSA-Eur itself adds when it solves. The downloads for 2013 are there (2027-01-01).

- `build_year.sh <regions> [year] [check|fetch|build]`: the script; `build_year.sbatch` runs it as a job.
- `config.year.yaml`: what differs from PyPSA-Eur's defaults. PyPSA-Eur is pinned by `configs/pypsa-eur/REVISION`
  (`8d4b7d30`, version v2026.09.0), with the Python environment of the electricity builds (PyPSA 1.4.0).

## Use (on a login node, from the repository root)

```
bash sectors/data/build_year.sh 90                      # check: what is open; downloads and builds nothing
sbatch --partition=io --qos=io --cpus-per-task=4 --mem=16G --time=12:00:00 sectors/data/build_year.sbatch 90 2013 fetch
sbatch sectors/data/build_year.sbatch 90                # build: standby, offline
sbatch sectors/data/build_year.sbatch 150               # after the 90 build has ended
```

- `check` makes the clone `$ESM_PROJ/external/pypsa-eur-sectors` if it is missing (local, no internet) and hard-links
  into it what the electricity builds downloaded (no space). The electricity clone is only read.
- The downloads are for both sizes; `fetch` is needed once per year. Run one build at a time.
- Resources, logs and snakemake's state are in `/p/tmp/$USER/esm/sectors`. The result is
  `$ESM_PROJ/data/raw/sectors/sec<regions>y<year>_3h.nc`, recorded in `data/processed/PROVENANCE.toml`.
- The ratings of the overhead lines by weather come from `line_rating.py`, not from PyPSA-Eur's rule: same function and
  formulas, the weather read once (some minutes; the rule had not ended after 2 h 20 min). One difference: north of
  65 degrees everything of the satellite's is missing (sunshine, the sun's position), and the rule leaves 138 lines in NO,
  SE, FI without a rating. Only these are filled: the sun's position by the formula, the sunshine from the nearest cell to
  the south that has a value. All other values are the rule's.
- `rules.py` (last step of the build) adds what PyPSA-Eur's `solve_network.py` would: 1 663 pairs of capacities that are
  one (battery and tank pumps, return directions of pipes, DC lines and the distribution grid) into `..._3h_ties.txt`, the
  limit on stored CO2 (200 Mt a year) into the file, availabilities below 1 % to zero. Not taken over: its random small
  costs and the losses of the lines. The reader gets the ties by `tied=`.
- Known fault: without sunshine from the satellite north of 65 degrees, solar power and heat there count as none. NO0 1 has
  no solar power and no solar heat at all, NO0 2, SE0 1 and FI0 0 too little solar heat.
- Checked on 90 regions, 2013 (built 2027-01-01, 20 minutes with what was there): 2 920 steps, no gap and nothing infinite in
  any series; 10 849 flows, 1 469 levels, 6 512 free capacities; 8 steps across the year solved by HiGHS, every condition
  kept, gaps 6e-7 of the cost, some 660e9 EUR a year (carbon_management.nc: 690e9).

## Downloads

Open for 2013: **about 0.61 GB**, no key, no registration. Sizes are the servers' `Content-Length` (read 2027-01-01).

| data set | from | MB |
|---|---|---|
| JRC-IDEES 2023 (energy use by sector) | data.pypsa.org | 365 |
| UNFCCC emissions v23 | data.pypsa.org | 95 |
| NUTS 2013 shapes | data.pypsa.org | 62 |
| Eurostat energy balances; household balances | data.pypsa.org | 23; 0.3 |
| SciGRID_gas IGGIELGN (gas network) | data.pypsa.org (Zenodo refuses the client) | 21 |
| CO2Stop storage sites; ENSPRESO biomass | data.pypsa.org | 16; 16 |
| heating degree days per country | data.pypsa.org | 4.2 |
| GEM gas, cement, steel trackers | data.pypsa.org | 1.8; 1.1; 0.7 |
| H2 salt caverns; industrial sites (Hotmaps) | data.pypsa.org | 1.8; 1.1 |
| technology costs v0.15.0, `costs_2040.csv` | data.pypsa.org | 0.3 |
| ports, NUTS3 population, nitrogen statistics, mobility profiles | data.pypsa.org | under 0.5 together |
| Swiss energy balances; Swiss GDP and population; Swiss vehicle stock | bfe.admin.ch, bfs.admin.ch, datawrapper | first two: size not given (a few MB, estimate) |

Already on the cluster (`$ESM_PROJ/external/pypsa-eur/data`, sizes on disk with unpacked files):

| data set | MB |
|---|---|
| weather cutout `europe-2013-sarah3-era5.nc` (ERA5 and SARAH-3) | 6 596 |
| ship traffic raster; synthetic electricity demand; NUTS 2021 shapes | 535; 465; 256 |
| CORINE land cover; OSM boundaries; OPSD demand; EEZ; GEBCO; OSM grid; ENTSO-E demand; Natura; power plants | 20 to 110 each |
| population, GDP, runoff, ARDECO, energy atlas, NESO, ONS, DESNZ, World Bank, CO2 prices | under 16 each |

Another weather year needs its cutout, `europe-<year>-sarah3-era5.nc` from data.pypsa.org, **6.6 to 7.0 GB** (2010,
2012 and 2019 answered; other years not looked at). A Copernicus CDS key is needed only to make cutouts oneself.

Licences (from memory, not checked): the sets are open, mostly CC BY 4.0 or the EU reuse terms; OpenStreetMap is
ODbL; the NUTS shapes (EuroGeographics) are limited to non-commercial use. Check PyPSA-Eur's licence table before
publishing maps or data.

## Size, time, memory (all estimates)

From the electricity build of 256 regions in 10 countries (measured: 26 min on 4 cores with its downloads, peak
8.5 GB in one profile rule, 0.74 GB of intermediates, final network 53 MB for 8 760 steps):

| | 90 regions | 150 regions |
|---|---|---|
| run time on 8 cores | 0.5 to 1.5 h | 0.7 to 2 h |
| peak memory | 20 to 30 GB | 25 to 40 GB |
| intermediates in `/p/tmp` | 3 to 8 GB | 4 to 10 GB |
| final `.nc` | 40 to 100 MB | 70 to 170 MB |

The job asks for 8 cores, 64 GB, 12 h. In the project: about 2 GB (clone, downloads, unpacked files, both networks).
**The project was at 49.65 of 50 TiB (soft) on 2027-01-01**; the script stops with less than 50 GiB left.

## Choices to confirm

| choice | set to | recommendation |
|---|---|---|
| weather year | 2013, the year of the electricity model; its cutout is here | keep |
| countries | the example's 33 (the electricity build has 10) | keep: 90 regions then compare with the example |
| regions | 90 and 150 in all, shared among countries by PyPSA-Eur | keep |
| steps | 3 h means | keep |
| cost year | 2040, as in the example (horizon 2050) | keep; 2050 gives cheaper technology |
| cost data | v0.15.0 (example v0.6.0) | keep the new one |
| CO2 limit | net zero (0 of 1990), as the example | keep |
| CO2 storage | 200 Mt a year at 10 EUR/t (defaults 250 and 30) | as the example |
| transmission | AC and DC volume at most 1.2 times today's (`v1.2`); TYNDP projects only, those under construction at zero | keep |
| technologies | as the example: no ammonia carrier, no H2 turbine, no biomass to liquid or methanol, no e-biofuels, no methanol power, no pit storage, Allam cycle, H2 storage nearshore only; extendable: solar, onshore, offshore AC and DC, OCGT, battery, H2 | as the example; the defaults have more options, a second variant later |
| potentials | onshore wind 1.2 MW/km², solar 5 (defaults 3 and 5.1) | as the example |
| energy statistics | year 2023 (example 2011), industry 2023 (example 2015) | keep the new ones |

## Where this differs from `carbon_management.nc`

It was made with PyPSA-Eur 0.8.1 (a study's own branch), we use v2026.09.0. Not reproducible by settings: the grid
map (now OpenStreetMap), the clustering of regions, demand data, the cost data, transport and heat assumptions that
changed their form, new default options left on (e.g. heat venting, regional oil demand). So totals will not match
the example's. The settings were compared by reading both configurations, not by comparing networks.

## Open before the result can be used

- **`sectors/src/network.jl` will not read the CO2 limit.** The pinned version writes it as a global constraint of
  type `co2_atmosphere` (the example: `primary_energy`), which the reader rejects ("limit CO2Limit: type ..."). Its
  meaning: the level of the CO2 atmosphere store at the last step is at most the constant. The reader needs that
  type.
- Other attributes new to the reader may turn up; only the built file can show them.
- The network has no solution, and no ties (battery charger and discharger, the two directions of a pipe): PyPSA-Eur
  adds these when it solves. See `sectors/README.md`.
