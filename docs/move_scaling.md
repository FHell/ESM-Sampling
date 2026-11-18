# Cost per sweep of every move family, and how to bring the outliers within the scaling rule

> Development note of experiment E33 ([experiments.md](experiments.md)): a Fable subagent's study at
> the user's request (2026-11-07, "Send out a Fable agent that studies the asymptotics of moves designed
> so far and thinks about how to improve the scaling. Mostly theoretical."). Reviewed by the main
> session, which checked against the code and the H5 reports: the three time classes for odd T
> (`tclasses`, `device/src/rounds.jl`), the `sblkg` padding to the largest group (`block_umax`,
> `device/src/blocks.jl`), the caps of 16 (null directions) of H5's `tdir`/`tdir0` rows at both
> shapes, and `tpot`'s cap 141 → 151. The system-level consequences are in
> [system/moves/README.md](system/moves/README.md) ("Scaling rule") and
> [system/roadmap.md](system/roadmap.md) §6. Code references are to the commit of 2026-11-07.

Theory note for the main session, 2026-11-07. Everything below rests on reading the code
(`device/src`, `src/`), the documents (`docs/system/moves/*.md`, `sampler.md`, `device.md`,
`performance.md`) and two measurements that already exist: the H5 per-family reports
(`campaigns/H5/runs/H5-fams40_6h-2947653_1/report.txt`, `H5-fams256_24h-2947653_3/report.txt`:
rounds, sites per round, moves per sweep, slope-jump caps, kernel breakdowns) and the CPU table
of `performance.md` §3. One quick Julia call read the two model files for the network statistics
(degree, colouring, units per node, countries); nothing was compiled, no Slurm job was started,
nothing in the repository was changed. Where a statement is an extrapolation it says so.

## 0. Notation and the sizes that matter

| symbol | meaning | 40 nodes | 256 nodes | full Europe (assumed) |
|---|---|---|---|---|
| $T$ | time steps | 365 (daily), 1 460 (6 h) | 365 | 8 760 |
| $N$ | nodes | 40 | 256 | 4 000 |
| $E$ | lines (measured) | 79 | 480 | ≈ 2N = 8 000 |
| $\Delta$ | max node degree (measured) | 7 (mean 3.95) | 8 (mean 3.75) | 10–15 (hubs) |
| $\chi_2$ | distance-2 colours, greedy `colour_d2` (computed) | 9 | 10 | ≈ 12–20 (≤ Δ²+1) |
| $G$ | max dispatchable units per node (`gmax`; measured: gas, nuclear) | 2 (mean 1.07) | 2 (mean 1.09) | 2–6 (brownfield vintages raise it) |
| $S$ | storage units (measured: H₂, PHS, battery, hydro) | 117 (≈ 2.9/node) | 632 (≈ 2.5/node) | ≈ 10 000–12 000 |
| $S_{\rm long}$ | units with ≥ 24 h (hydro, PHS, H₂) | 77 | 376 | ≈ 5 000–6 000 |
| $n_c$, $U_{\max}$ | countries; largest cell–class group (= nodes of the largest country) | 10; 14 | 10; 83 | 33; ≈ 500–600 (DE) |
| $K_s$ | storage classes | 4 | 4 | 4 |
| $C$, $B$ | chains per program; sites per round | 4; ≤ 32 768 | | |

> Correction (2026-11-18, check C1 in [mixing_ladder.md](mixing_ladder.md) §5): `gmax` is 3, not 2,
> at 40 and at 256 nodes — run-of-river has a utilization field, so nuclear, ror and gas meet at
> some nodes.

Units of work: a device site costs about (term columns) × (local points per column) ≈ the
slope-jump *entries* of the site, plus one sort of the entries (a log factor), plus the
gathers/scatter of its columns. The plain families use the dense form (points × columns, both
small). The memory of a round is $8\,C\,B\,e$ bytes with $e$ = entries (slope-jump) or points ×
columns (dense), capped at `DENSE_BUDGET` = 256 MB by splitting the round (`plan`,
`device/src/rounds.jl:1018-1036`); a compiled round holds about six such tensors.

Measured per-chain-move costs (H100, 4 chains, FP64, H5) are quoted as "µs/move"; they are the
report's `s/sweep / (C · moves)`.

## 1. The table

### 1.1 Operation families on the device (with their CPU counterparts)

"Sites/sweep" is per chain; "rounds/sweep" is what the schedule gives before the memory split,
with the dependence in words. "Within" = $O(TN\log TN)$ per sweep with a per-move cost bounded
in $N$ and $T$ up to logs; "letter" = within the rule by the count argument (dense moves at
$O(T)$ per sweep) but with a constant that makes it the problem at scale; "outside" = cost per
sweep superlinear in $TN$ or per-move cost growing with $N$ or $T$ at $O(TN)$ moves.

| device family (CPU) | sites per sweep | cost per site (columns; measured entries/cap) | rounds per sweep and what sets them | padding | memory / split | cost per sweep | rule | code |
|---|---|---|---|---|---|---|---|---|
| `:gen0`, `:gen`, `:uc` (finest dispatch/UC atoms, `unit`) | $N G' T$ (102 k at 40×6 h, 142 k at 256×d) | 1 unit term + 1 slot (UC: 2 terms), ≤ 40 points × 7 cols; 0.003 µs/move | $G'$ (units per node) × [classes 2–3 for `:gen`/`:uc`] × chunks of 32 768 | none | tiny; chunks by `bdefault` | $O(TNG)$ | within | `rounds.jl:241-254,508-581` |
| `:pair0`, `:pair` (`pair`) | $N\binom{G}{2}T$ | 2 unit terms + 1 slot; 0.013 µs | pairs per node ≤ $G(G-1)/2$ × classes × chunks | none | tiny | $O(TNG^2)$ | within | `rounds.jl:255-263` |
| `:soc` (finest SoC atoms) | $S T$ (171 k / 231 k) | 2 SoC terms + 2 slots; 0.013–0.020 µs | $S_m$ (storage per node, 4) × classes × chunks | none | tiny | $O(TS)$ | within | `rounds.jl:264-267,618-632` |
| `:link` (link atoms) | links × $T$ | 1 link term + 2 slots | edge colours of the links (3 at 40, 1 at 256) | none | tiny | $O(T\,\text{links})$ | within | `rounds.jl:209-220,268-272` |
| `:theta3`, `:theta5`, `:theta` (`potential`) | $N T$ | deg lines + deg+1 slots, dense form ≈ (deg·knots)², padded to the bucket's max degree (3, 5, Δ); 0.022–0.09 µs | $\chi_2$ colours × chunks (all steps in one round) | to 3, 5, Δ: the `:theta` bucket (deg ≥ 6: 6 of 40, 10 of 256 nodes) pays Δ² | small | $O(TN\Delta^2)$ | within | `rounds.jl:35-45,273-279,646-670` |
| `:spair0`, `:spair` (`spair`, unit rule) | $S T$ | 2 SoC + 2 gen (+3 UC) + 2 slots; 0.019–0.033 µs | $S_m$ × classes × chunks | none | small (dense) | $O(TS)$ | within | `comp.jl:34-50,188-220` |
| `:tsoc`, `:tsocL` (`tsoc`, `tsocL`) | $S T$ | 2 SoC + $2G$ kinked gen (+UC) + 2 slots; 101 points × 16 cols dense, 218 entries (cap 106); 0.05 µs | $S_m$ × classes × budget chunks (17 k sites/round at 256) | gen columns to $G$ | 256 MB cap | $O(TSG)$ | within | `comp.jl:51-55,288-361` |
| `:tpot`, `:tpotL` (`tpot`, `tpotL`) | $N T$ (57 k / 93 k) | Δ lines + (Δ+1) slots + (Δ+1)G kinked gen (+UC) ≈ 31–35 cols; cap 141 → 151; **0.41 → 0.73 µs** | $\chi_2$ × classes × budget chunks: 18 → 40 rounds | lines and node slots to the **global** Δ (`family_degree` for non-θ families, `rounds.jl:347`), gen to $G$ | 256 MB cap (5–6 k sites/round) | $O(TN\,\Delta G)$ | within by design; measured 3.0× per sweep for 1.6× $NT$ = 1.8× per move, **unexplained by the entries (+7 %)**; candidates §1.3 | `comp.jl:56-61,94-103,367-430` |
| `:sblk{L}`, `:sblkL{L}` (plateau/shape, one unit) | $S\,T/L$ per $L$ ($L$ = 2…32) | $(L+1)$ SoC + $(L+1)$ slots + $(L+1)G$ gen + $(L+2)G$ UC; cap 79–247; 0.09 µs ($L$=2) … 1.7 µs ($L$=32) | $S_m$ × 2 parities × chunks | gen to $G$ | slope-jump above $L$=2 | $O(TSG)$ per $L$; $O(TSG\log T)$ for a full dyadic set | within | `blocks.jl:76-98,104-129,207-276` |
| `:sblkg{L}`, `:sblkgL{L}` (cell–class aggregate blocks) | $n_c K_s\,T/L$ per $L$ (1 530 / 350 at $L$=32) | as `:sblk` with $U$ units: $U(L+1)(1+G)$ + UC; cap **598 → 3 319** ($L$=2), **3 111 → 18 291** ($L$=32); **27 → 316 µs** ($L$=32), 1.6 → 12 µs ($L$=2) | max groups per cell (≈ $K_s$) × 2 parities × budget chunks (25 sites/round at 256, $L$=32) | **every group padded to $U_{\max}$ = nodes of the largest country** (`block_umax`, `blocks.jl:138,178`): $n_c U_{\max}$ = 140 (40 nodes), 830 (256), ≈ 20 000 (Europe) unit slots against $S/K_s$ real | 256 MB cap → few sites per round | $O(T\,n_c K_s U_{\max}(1+G)\log)$ per length = $O(TN)$ × padding, × 5 lengths, **but per move $O(U_{\max}L)$ with $U_{\max}\propto N/n_c$**: per step $\sum_L n_cK_s/L \approx n_cK_s$ (≈ 130 at 33 countries) group moves whose column-steps sum to $5K_s(n_cU_{\max})G$ ≈ 100 dense moves' worth | **letter only**; the largest family at full Europe (§1.4) | `blocks.jl:137-172` |
| `:cell{q}`, `:cellu{q}`, `:cellpair{q}` (`cell`, `cellpair`) | cells$_q$ × $T$ per level: level 1 (network) $T$, level 2 (countries) $n_c T$, level 3 (nodes) $NT$ | $N_c$ unit cols (+$N_c$ for the pair, + UC) + $N_c$ slots, $N_c$ = largest cell of the level; cap 195 → 1 105 (`cell1`), 283 → 1 465 (`cellpair1`); 0.31 → 3.0 µs (`cell1`), 0.12 → 0.99 µs (`cell2`) | `level_rounds` (1 at `cell_power` 1) × classes × chunks | level 2 padded to the largest country: 10 × 14 = 140 slots for 40 nodes, 10 × 83 = 830 for 256 (3.2–3.5× the nodes) | slope-jump at levels 1–2 | level 1: $O(TN)$ (one dense move per step); level 2: $O(T n_c N_{c,\max})$; level 3: $O(TN)$; total $O(TN)$ × (levels + padding) | within (3 fixed levels; the measured 2.3× is padding ratio growth + $N\log N$ entries at level 1 + small rounds at $T$=365, §1.3) | `cells.jl:46-49,63-83,87-114,191-205` |
| `:tdir`, `:tdir0`, `:tdirL` (`tmode`, `tline`, `amode` and variants) | $T$ (one site per step; 1 460 / 365) | **every** line ($E$), every node slot ($N$), $NG$ gen (+UC), one kink per node; 325 cols, ≈ 3 300 entries at 40 nodes with real directions (laptop profile, 37 µs); H5: **cap 16 ⇒ null directions** (no flow basis, no learned modes at plan time): 1.3 → 13 µs measures the skeleton only | classes × budget chunks: 2 rounds of 730 sites → 5 rounds of 91 | gen to $G$; the site is dense by construction | 256 MB cap: $8CB\,e$ with $e\approx$ 90 k at 256 → 91 sites/round; at 4 000 nodes ≈ 2–3·10⁵ entries, ~6 sites per round at $C$=4 | $O(T(E+NG)\log)$ = $O(TN\log N)$ | **letter** (one dense move per step and sweep, as the design intends); not a cost problem at full Europe (≈ 1–2 s per sweep, §1.4) but a memory/occupancy one and of low mixing value per cost (§3.3) | `tdir.jl:29-66,68-131,195-221` |
| `:xpair` (`xpair`, global re-routing) | $T$ (1 345 / 353 valid) | 2 gen + $N\Delta$ line slots + $N$ slots; cap **739 → 4 332** (∝ N); **1.8 → 19.7 µs** | classes × budget chunks (89 sites/round at 256) | all $N$ node slots × Δ line slots | as `:tdir` | $O(TN\Delta\log N)$ | letter; redundant with `:xloc` (§2.4) | `sparse.jl:25-31,44-65,328-342` |
| `:tcutw`, `:tcutLw` (wide Haar atoms of `tcut`, `acut`) | ≤ $T$ | $N$ node slots × Δ lines + $NG$ gen (T2 kinks) | classes × chunks | all $N$ slots | as `:tdir` | $O(TN\Delta G\log)$ | letter (atoms with support > 16 nodes: the coarse contrasts carry most of a mode's $c^2$, so most `tcut` draws land here) | `sparse.jl:25-31,55,286-310` |
| `:tcut`, `:tcutL` (small atoms ≤ 16 slots), `:xloc`, `:xlocc` (`xloc`, `xlocc`) | ≤ `sparse_pack` = 8 per step: $8T$ **independent of $N$** (3 972 / 2 273 for `:xloc`) | 16 slots × Δ lines + 16 G gen (+2 pair units) ≈ 180 cols; cap 147–265; 0.65–1.3 µs | classes (sites packed per step by disjoint slots) | to 16 slots and Δ | small | $O(T)$ | within (cheap) — **under-sampled**: the CPU runs $0.6N$ `tcut` and $0.5N$ `xloc(c)` per step; at 4 000 nodes 8 per step is $1/300$ of that (§2.5) | `sparse.jl:29-31,44-65` |
| `:dshp{L}` (learned dispatch shapes) | $N\,T/L$ per $L$ | $2L$ gen + $L$ slots + UC; cap 16 in H5 (shapes zero until learned) | 2 parities | none | small | $O(TN)$ per $L$ | within | `dshape.jl:54-78,102-139` |
| `:slong`, `:slongL` (`slong`) | $32\,S_{\rm long}$ per sweep (`slong_moves`; 1 888 / 10 944) | **$T$ SoC columns + $T$ balance slots** + $2G$ kinked gen (+UC); entries ≈ 5.7 per step: cap **8 361 at $T$=1 460, 2 230 at $T$=365**; **79 µs ($T$=1 460), 16.8 µs ($T$=365): ∝ T** | $S_{m,\rm long}$ × 32 = **96 rounds**, each one site per node (40 / 256 sites) | SoC columns to $T$ | not split at these sizes; at $T$=8 760 ≈ 5·10⁴ entries, 5 MB per site per chain → ~12 sites per round at $C$=4 | $O(32\,S_{\rm long}\,T\log T)$ = $O(TN)$ with the constant $32\times 6$ entries per step | **letter only**: a dense-in-time move at $O(32 S_{\rm long}) = O(N)$ per sweep; ≈ 80 s per sweep at full Europe hourly (§1.4) and the dominant memory/round-count item | `slong.jl:25,30-46,62-75,104-157` |
| `:slevel` | $S_{\rm long}$ | $T$ SoC + $T$ slots, no compensation; 77 → 15 µs (∝ T) | $S_{m,\rm long}$ rounds | to $T$ | as `:slong` | $O(S_{\rm long}T)$ | letter (one per unit: ≈ 2–3 s at full Europe; same fix as `:slong`) | `slong.jl:49-54,78-83,175-198` |
| `:sxpair`, `:sxpairn` (`sxpair`) | ≤ 8 per step: $8T$ **independent of $N$** (1 318 / 816 cross-node) | 2 end steps × 16 slots × (Δ lines + G gen) + 4 SoC; cap 685–706; 2.4–4.5 µs | classes (packed per step over the window τ−2…τ+1) | 16 slots, Δ | small | $O(T)$ | within; under-sampled as the sparse families (the CPU does ≈ 60 per unit and sweep) | `storagepair.jl:33-55,70-109` |
| `:sxlong`, `:sxlongn` (`sxlong`) | `sx_moves` = 8 rounds × ≤ $N/|{\rm nodes}|$ packed sites (19 / 98 cross-node; 116 / 592 same-node) | as `:slong` for two units (2T SoC columns + slots) + the pair template at 2 steps; cap 16 645 → 4 852 (∝ T); 244 → 46 µs | 8 rounds (`SX_MOVES`), ≤ 2N draws each | to $T$ and 16 slots | as `:slong` | $O(8\,N\,T\log T)$ | letter (as `:slong`; the count per unit is ≈ 1.6 per sweep against the CPU's 8) | `storagepair.jl:26-27,56-66` |

### 1.2 Operation families that exist only on the CPU (frozen kernels) and the non-operation moves

| CPU family | moves per sweep | cost per move (measured 40 / 256, µs) | cost per sweep | rule | notes / code |
|---|---|---|---|---|---|
| basis `atom` of every field (angles: component → country → node with a balanced binary tree inside each country; dispatch, SoC, link) | all coordinates: 233 / 1 280 per step → $T\cdot O(N)$ | 14.8 / 47.9 | node support of a Haar basis sums to $O(N\log N)$ per field and step; the line support of the angle atoms to $O(N)$; with the walk's sort $O(TN\log^2 N)$ | within (log factors) but measured 3.2× per atom for 6.4× nodes (support of the coarse atoms plus cache effects); the device replaces the finest atoms by coordinates and has **no coarse atoms** (cell templates only at 3 levels) | `src/flowmoves.jl:374` (`haar_theta`), `src/spatial.jl:103-240`, `performance.md` §3 |
| `xpair` | rate 0.03 × $4N$ per step = $0.12NT$ | 12.2 / 62.5 (∝ N: sparse Cholesky re-routing over the component) | $O(TN^2)$ | **outside** | `src/local.jl:88` (`reroute!`), `sampler.md` §4.2 |
| `tmode`, `tline`, `tmode0`, `tline0` (+ adaptive `amode`, `amode0`, `amodeL`, `tmodeL`, `tlineL`) | 0.05 × 4N each: $0.8NT$ dense moves per step in the flow kernel, $1.2NT$ in the adaptive one | `tmode` 34.5 / 276, `tline` 15.8 / 79.5, `tmode0` 25.7 / 379, `tline0` 11.3 / 62.4 (∝ N) | $O(TN^2)$ | **outside** (the flow sweep is 1.6× the plain sweep at 256 nodes and would be ≈ 40× at 4 000) | `src/flowmoves.jl` (`prep_tdir!`, `prep_tline!`, `prep_amode!`) |
| `tcut`, `acut` (+L) | 0.15 (+0.1) × 4N per step | 15.8 / 34.3 (the dominant atoms of a mode are coarse: support up to the component) | between $O(TN\log N)$ and $O(TN^2)$ depending on which atoms carry the modes' $c^2$ | at risk (the device splits them into `:tcut` ≤ 16 slots and `:tcutw` wide at 1 per step) | `src/flowmoves.jl:384` (`localize`: ≤ 8 atoms carrying 90 % of $\|c\|^2$) |
| `cell`, `cellpair` | 0.1 × 4N each | 2.7 / 3.1, 4.0 / 5.3 | expected cell size per draw = $\sum_q p_q N/\text{cells}_q$ = levels·N/Σcells ≈ 3 at `cell_power` 1: $O(TN)$ | within | `src/local.jl:281-283` (`qcum`) |
| `xloc`, `xlocc`, `pair`, `unit`, `potential`, `spair`, `tpot`, `tsoc` | 0.04–0.3 × 4N | constant in N (2.4–8.2) | $O(TN)$ | within | `performance.md` §3 |
| storage multiscale sweep (prob. 1/2 per sweep): plateaus/shapes, $L\in\{2,…,128\}$, 8 moves per block, one unit or a cell–class group | per $L$: $8\,T/L$ blocks × (units or groups) | $O(L)$ steps per move (1.3 ms at $L$=128); group moves $O(UL)$ | $O(8\,S\,T\log T)$ + groups $O(8\,n_cK_s\,U_{\max}T\log T)$ | within / letter (as `:sblkg`) | `src/local.jl` (`storage_ms_sweep!`), `moves/storage.md` |
| `slong`, `slevel` (prob. `storage_long` = 1) | $32 S_{\rm long}$ + $S_{\rm long}$ | compact interior terms: 30–130 µs at $T$=365, evaluated only where the box is left ⇒ ≈ $O(\text{exits})$ not $O(T)$ | $O(S_{\rm long}(\text{exits}+\log T))$ per move: within; the device form is $O(T)$ per move (above) | within on the CPU | `src/storage_long.jl:245` |
| `sxpair` (rate `storage_xpair` 0.1), `sxlong` (8 per unit) | ≈ 60 per unit; 8 per unit | ball template (bounded); as `slong` for two units (0.1 ms) | $O(TS_{\rm long})$ | within | `src/storage_cross.jl:473` (`sx_rounds`, footprints) |
| learned shapes sweep (adaptive) | 8 moves per block, blocks of one parity | $O(L)$ / $O(UL)$ | as the multiscale sweep | within / letter | `src/adaptive.jl` |
| `kscale`, `kpeak` (per investable unit, per pass) | ≈ units | $O(T)$ each (+ bias cache) | $O(T\cdot\text{units})$ = $O(TN)$ | within | `moves/capacity.md` |
| `kop` (unit and carrier moves) | units + carriers | unit: $O(T)$; carrier: $O(TN)$ (every unit of the carrier with its node's compensators) | $O(TN\cdot\text{carriers})$ | within (a dense move at $O(1)$ per pass) | `src/kop.jl` |
| Langevin step + dispatch following + repair (replica sampler) | 1 per replica step | scores $O(TN)$ accumulated in the sweeps; `follow_capacities!` $O(TNG)$ (kop curves at every unit); repair: restricted plain sweeps $O(TN)$ per pass | $O(TN)$ per step | within | `sampler.md` §11.2 |
| replica weather process: pCN of $(e, w)$, regime window, FFBS; dispatch compensation | 1 per burst | pCN $O(T\cdot\dim)$ elementwise; window $O(BK^2)$; compensation $O(TN)$ | $O(TN)$ | within | `moves/weather.md` |
| fine-level weather coordinate moves (CPU, not planned on the device) | $f$ × (all innovation coordinates ≈ $T N_w$ levels) per fine step | a $z_0$ coordinate reaches every node of its step window: compensation at $O(N)$ nodes × window | $O(f\,T N_w N\,\text{window})$ = $O(TN^2)$ at $N_w\sim N$ | **outside** (retired in favour of pCN) | `src/weather_fine.jl`, `sampler.md` §7.2 |
| joint $z_0$ blocks | ≈ 1 per fine step | $O(\text{window}\cdot N)$, superlinear in the window (24–600 ms) | $O(TN)$ | within | `moves/weather.md` |

### 1.3 What the H5 growth factors actually measure

The two H5 shapes change $N$ (×6.4), $T$ (÷4), $T$'s parity and the padding at once. Reading the
reports, the per-sweep factors of the deviation note decompose as follows (per-move factors are
40×6 h → 256×daily, from the reports):

- **Count effects that are not scaling.** $T$ = 365 is odd, so `tclasses` makes **three**
  classes, one of them the single step 365 (`rounds.jl:191`): every class-split family gets
  1.5× the rounds, a third of them tiny (26 sites for `tpot`, 4 chains). The per-round floor of
  the device loop (≈ 0.25 ms for `gen0`, several ms for the families with sorts) then counts
  against few moves. Separately, at $T$ = 365 the one-site-per-step families (`tdir`, `xpair`,
  `cell1`, `cellpair1`) have 182 sites per class instead of 730, and the memory budget cuts
  `tdir`/`xpair` to 89–91 sites per round: these families ran at low occupancy.
- **`tpot` (3.0× per sweep, 1.8× per move).** Sites per sweep grew exactly with $NT$ (1.64×).
  The site itself grew little: Δ 7 → 8 (node slots 8 → 9, line slots 7 → 8, gen columns
  16 → 18), cap 141 → 151. The 1.8× per move is therefore **not** the entries. Candidates, in
  the order I would test them (§4.2): the odd-$T$ third class (10 of the 40 rounds hold one
  step), and the commit's scatter-add, whose padded columns all point at column 1
  (`device_table`, `rounds.jl:384`: "padding → index 1"): with mean degree 3.75 against Δ = 8
  more than half of the (Δ+1)G gen columns and Δ line columns of a `tpot` site are padding, and
  the 256-node kernel list shows `input_scatter_fusion_1` at 1.0 ms per round (40 ms of the
  275 ms per sweep), the single largest kernel; atomics onto one address serialize.
- **`tdir`, `tdir0` (2.5×, 3.5×).** Both H5 configurations use `basis = "haar"` and no learned
  modes at plan time, so the direction source returned `nothing` and the caps are 16 (the
  margin alone, `jump_cap` at `rounds.jl:749-760`): **the H5 `tdir` rows time null directions**
  (gathers of 325–1 250 columns, zero slopes, a 16-entry sort). The per-move growth 1.3 → 13 µs
  is the column count ∝ $N$ at 91 sites per round. With real directions (laptop profile with a
  flow basis: 3 300 entries, 37 µs per move at 40 nodes) the sort of $O((E+NG)\cdot\text{points})$
  entries is added. Either way the family is $O(T\cdot N\log N)$ per sweep by construction.
- **`xpair` (2.8×).** Entries ∝ $N$ (cap 739 → 4 332), 353 sites per sweep at 89 per round:
  per move 11×, per sweep 2.8× because the sites fell 4× with $T$. Same structure as `tdir`.
- **Cell levels (2.3×).** Level 1 entries ∝ $N$ (cap 195 → 1 105), per move 10×, sites ÷4;
  level 2 padded slots 140 → 830 (3.5× → 3.2× the nodes: the padding ratio did not grow, the
  absolute slots did ∝ N); level 3 is a plain move. Within the rule; the growth is $N\log N$
  per site at level 1 at $O(T)$ sites, i.e. the dense move the rule allows.
- **`sblkg{L}` (2.1×, 27 → 316 µs per move at $L$=32).** The group size $U_{\max}$ = 14 → 83
  (nodes of DE), entries 3 111 → 18 291 (5.9×), per move 11.7× ≈ $U\log U$ at 25 sites per
  round (the kernel list is five payload sorts of 2.2 ms each). Sites per sweep ∝ $n_cK_sT/L$
  fell 4.4× with $T$. This family's per-move cost is proportional to the largest country's
  node count: the padded cost per sweep is $O(T\,n_cU_{\max}K_s(1+G)\log)$, which is linear in
  $N$ only because $n_c$ is fixed, with $n_cU_{\max}/({\rm real\ units})$ ≈ 3–7 of waste.
- **Within-rule families** grew ≤ 1.6× per sweep or fell (`slong` 1.2×: per move ∝ $T$,
  moves ∝ $S_{\rm long}$; `theta3` per move 0.036 → 0.022 µs: larger rounds, better occupancy).

So the deviation note's list contains two kinds: families whose per-move cost grows with a size
that grows with $N$ (`sblkg`: $U_{\max}$; `tdir`, `xpair`, `cell1`: $N$ itself, by design at one
site per step), and `tpot`, whose growth is not in its site structure and needs the checks of
§4.2 before any redesign. The CPU's dense transport families (`tmode`, `tline`, `xpair` at
$0.12$–$1.2\,NT$ moves per sweep) are the only ones outside the rule in the strict sense; on the
device they already run at $O(T)$ sites.

### 1.4 Extrapolation to full Europe hourly ($N$ = 4 000, $T$ = 8 760, $C$ = 4, H100 FP64, today's kernels)

Per-move costs from the 256-node report, counts from §1.1, per-move growth where the site grows
($U_{\max}$, $N$, $T$). These are order-of-magnitude estimates, not measurements; the cheap
check C1 (§4.2) gives the exact counts and entries.

| family | sites per sweep | per move | s per sweep (4 chains) | remark |
|---|---|---|---|---|
| `gen0`, `pair0`, `uc` | ≈ 4·10⁷ | 0.003–0.013 µs | 0.2–0.5 | |
| `soc`, `spair0`, `tsoc` | ≈ 1·10⁸ each | 0.02, 0.033, 0.053 µs | 2, 3.5, 5.6 | |
| `theta` buckets | 3.5·10⁷ | ≈ 0.04 µs | ≈ 1.5 | |
| **`tpot`** | 3.5·10⁷ | 0.73 µs (0.41 if the 40-node value holds) | **26** (14) | 250× `gen0` per move; see §2.6 |
| `sblk2…32` | $S T/L$: 5·10⁷ … 3·10⁶ | 0.086 … 1.7 µs | ≈ 25 (5 per length) | a full dyadic set to $T/2$ would double it |
| **`sblkg2…32`** | $n_cK_sT/L$ = 5.8·10⁵ … 3.6·10⁴ | $U_{\max}$ ≈ 600: ≈ 0.1 ms ($L$=2) … ≈ 2.5 ms ($L$=32), scaling the 256-node values by $U\log U$ | **≈ 200–400** | from 0.05–0.12 µs per unit-step measured at 256 nodes (11.9 µs/(83·3), 316 µs/(83·33)) × 8 760 steps × ≈ 20 000 padded unit slots × 5 lengths ≈ 50–80 s per length |
| cells (levels 1–3) | $T$, $n_cT$, $NT$ | 3 µs × 16 (level 1), ≈ 8 µs (level 2), 0.005 | ≈ 0.5 + 2.5 + 0.2 | |
| `tdir`, `tdir0` (real directions) | $T$ each | ≈ 2·10⁵ entries, ≈ 100 µs | ≈ 1–2 each | memory: ≈ 10 MB per site per chain → ≈ 6 sites per round, ≈ 1 500 rounds |
| `xpair`, `tcutw` | $T$ each | ≈ 100 µs | ≈ 1 each | |
| `xloc`, `xlocc`, `tcut`, `sxpair` | $8T$ each | 1–5 µs | 0.1–0.3 each | under-sampled 300× against the CPU rates |
| `dshp{L}` | $NT/L$ | 0.25 µs | ≈ 0.5 per length | |
| **`slong`** | $32 S_{\rm long}$ ≈ 1.9·10⁵ | 16.8 µs × 24 ≈ 400 µs | **≈ 80** | plus ≈ 1.6·10⁴ rounds of ≈ 12 sites (memory) |
| `slevel` | 6 000 | ≈ 400 µs | ≈ 2.4 | |
| `sxlong`, `sxlongn` | ≈ 8 × N/5 ≈ 6 400 | ≈ 1 ms | ≈ 7 | |
| **sum** | | | **≈ 350–550**; without `sblkg`, `slong` in their present form **≈ 80**; ≈ 50 in Float32 | the `performance.md` §7 estimate of 10–20 s assumed localized moves and the plain families' constants |

The rule, read literally, is satisfied by every device family. What the extrapolation shows is
that two families satisfy it with constants of 30–100 plain sweeps (`sblkg`, `slong`), one with
a constant of 10–20 (`tpot`, the sum of the dyadic blocks), and the rest are cheap. The
redesigns below target the constants of the first two and the mixing value of the dense ones.

## 2. Redesigns

Every redesign keeps the line-move construction of `sampler.md` §5.1: a direction chosen from
$(k, x)$, the network, fixed probabilities and frozen tables (or a coordinate line of a
reparametrization with its Jacobian), drawn exactly along the line. For each I state what the
selection depends on, what happens to compensation and Jacobian, and what the cost becomes.

### 2.1 Long storage moves (`:slong`, `:slevel`, `:sxlong`; also long plateaus of `:sblk`): first-exit region and ramped ends

**Why it scales badly.** A site carries one SoC column and one balance slot for every step of
the cycle (`slong_cols`, `slong.jl:62-75`; `build_slong` builds `ssoc(z4, T; …)` at 115-117),
so a site is $O(T)$ columns and $O(T)$ entries (5.7 per step measured) whatever the interval,
and the payload sort is over all of them. The CPU form evaluates the interior only where an
instant leaves the box (`storage_long.jl`), which the device cannot do per site.

**What the interior terms do.** For a plateau every raised instant moves by the same $t$; the
interior cost change is exactly 0 as long as every raised instant stays in $[0,1]$, i.e. for
$t \in R(s) = [-\min_j e_j,\ 1-\max_j e_j]$ over the raised instants $j$ (and the interior
powers do not change, so neither do the interior balance slots). Outside $R$ the box penalty
$c_{\rm viol}$ adds a slope jump at every instant's exit, in the order of the order statistics
of $e_j$ — these $2L$ jumps are what the sort pays for.

**Redesign A (first-exit region, exact).** Restrict the line draw to the connected component
$R(s)$ of $\{t : \text{every raised instant of the site is inside its box at } s(t)\}$ that
contains 0, and skip the site ($t = 0$) when some raised instant is outside the box at $s$.
Invariance: $R$ is defined by the states on the line, not by the starting point, so
$R(s(t')) = R(s)$ for every $t' \in R(s)$ (it is an intersection of intervals
$\{t : 0 \le e_j + t \le 1\}$); the kernel is a Gibbs draw of the line conditional restricted
to $R$ when $s \in R$ and the identity otherwise, which satisfies detailed balance for the line
target in both cases (the same argument that makes the root and cap guards exact in
`device.md` §3: the restriction is a property of the whole line). The compensation at the two
end steps (pro-rata kinks with the nominal requirement `soc_qadj4`, or the linear rule) and the
Jacobian step are unchanged, because they are evaluated at the end steps only. The host draw
(unit, $a$, $L$) is unchanged. Cost per site: the two end steps' columns ($2 + 2G$ kinked
columns + UC) plus **two masked reductions** (min and max of $e$ over the raised instants:
$O(L)$ elementwise reads, no term evaluation, no sort entries) that give the ends of $R$ as two
primary breakpoints. Entries per site $O(G)$ instead of $5.7\,T$; the memory per site $O(G)$;
the sweep's `slong` cost at full Europe falls from ≈ 80 s to the order of `tsoc` (≈ 5 s) plus
$32 S_{\rm long} T \times 8$ B ≈ 13 GB of reads per chain (≈ 10 ms at H100 bandwidth). The
same applies verbatim to `:slevel` (all instants raised: $R = [-\min e, 1-\max e]$),
`:sxlong(n)` (both units, B with weight $-\rho$: $R$ is the intersection of the two units'
intervals) and to the plateau profile of long `:sblk` blocks. What is lost: the move never
pushes an interior instant out of the box. Beyond the first exit the penalty slope
$\beta_v c_{\rm viol} w h$ per unit $t$ makes that mass negligible at equilibrium (E32: the
penalty part of the cost is ≈ 0 at equilibrium); far from equilibrium (`penalty` ≈ 1.5–3·10¹⁰ €
per replica in flight, E32 §2.3) sites with an instant already outside are skipped and the
`:soc` coordinates repair the box first. The skip rate is countable like the guards.

**Redesign A′ ($K$ exits, if the skips matter).** Allow up to $K$ raised instants outside:
$R_K$ = the component of 0 of $\{t : \#\{j : e_j + t \notin [0,1]\} \le K\}$, which is again a
property of $s(t)$, hence line-invariant; it needs the $K+1$ nearest exit points on each side
(a masked top-$(K+1)$ over the block, $O(KL)$ elementwise) and the entry points of the ≤ $K$
instants currently outside; the potential inside $R_K$ carries their slope jumps as ordinary
entries. $K$ = 4–8 covers the warmup states. I would implement A first and measure the skips.

**Redesign B (ramped ends; a mixing redesign, §3.1).** The plateau profile $w = (0, 1, …, 1)$
moves energy with the power change $\pm\kappa_s t$ concentrated at the two end steps, so the
energy per draw is bounded by the end steps' power headroom, i.e. by $k\,\Delta t$: at hourly
resolution 24× less than at daily. A trapezoid profile with ramps of $m$ steps
($w_j = j/m$ for $j \le m$, 1 inside, $1 - (j-L+m)/m$ at the far end) spreads the change over
$2m$ steps with power $\pm\kappa_s t/m$ each, so the energy per draw at the same headroom is
$m$ times larger. The direction (unit, $a$, $L$, $m$ from a dyadic set, the profile) is a host
draw independent of the state; the compensation is the pro-rata rule at each of the $2m$ ramp
steps (as `:sblk` already does at every step of a shape) with its kinks and the product
Jacobian, exactly as now; the nominal requirement correction `soc_qadj` applies at every ramp
step. Cost per site $O(mG)$ columns plus the reductions of A over the flat part. With
$m \in \{1, 2, 4, …, 128\}$ drawn ∝ $1/m$ the expected cost per site stays $O(G\log)$.

### 2.2 Cell–class aggregate blocks (`:sblkg{L}`): bounded groups on the Haar tree, size buckets, thinning

**Why it scales badly.** A group is every storage unit of one class in one country
(`block_groups`, `blocks.jl:141-150`), and every site is padded to the largest group of the
whole partition (`block_umax`, `blocks.jl:138,178`). The per-move cost is $O(U_{\max}L G\log)$
with $U_{\max}$ the node count of the largest country, which grows ∝ $N$ at a fixed country
partition; the padding wastes a factor $n_cU_{\max}/(S/K_s)$ ≈ 3–7. Per step the family runs
$\sum_L n_cK_s/L \approx n_cK_s$ group moves (one per group and block), each of
$O(U_{\max}LG)$ columns: the rule's "one dense move per step" multiplied by about
$K_s \times$ (padded $N$)/$N$ × 5 lengths ≈ 100.

**Redesign.** (i) **Hierarchy instead of one level.** The Haar basis already orders each
country's nodes along the Fiedler vector into a balanced binary tree (`model.md` §2.2,
`haar_basis`); its internal nodes are nested sub-cells of sizes $2, 4, 8, …$. Groups of one
class per sub-cell at a few tree levels (e.g. $U \le 16$, $U \le 128$, the country) partition
the units at each level, so each level costs $O(T S (1+G)(1+1/L)\log)$ per length — the
single-unit `:sblk` cost — whatever $N$; the country level alone keeps the present cost. The
direction (equal utilization change over the sub-group) depends on the network partition and
the storage class only: fixed-direction construction, compensation and Jacobian per step as
now. (ii) **Size buckets.** Families `:sblkg{L}u{16|128|…}` padded to their bucket's largest
group, as `:theta3/5` and the cell levels already are; a group larger than the bucket is split
along the tree. This removes the padding waste. (iii) **Thinning.** The country level (and the
long lengths) need not run every sweep: draw the (level, $L$) subset per device call on the
host (a state-independent choice; the sweep kernel is then a mixture over calls, still
invariant) so that the expected cost per sweep of the aggregate family is that of one or two
`:sblk` lengths. The static table shapes per family are kept; a family not drawn for a call
gets empty rounds (its `on` mask 0), which costs its gathers but not its sort — or, cleaner,
separate compiled programs per subset once compile caching exists (roadmap §5).

Cost after (i)–(iii): $O(T S G\log)$ per sweep (within, with a constant of 2–3 `:sblk` lengths
instead of 30–100 plain sweeps); the per-move cost bounded by the bucket size. What is kept:
the country-wide aggregate direction (at a lower rate) and its sub-cell versions, which are
what a multigrid argument wants (§3.2).

### 2.3 Cell templates (`:cell{q}`, `:cellpair{q}`): intermediate levels and size buckets

The device has three levels (network, countries, nodes; `CELL_LEVELS` is an upper bound, the
partition `E.parts` has 3 entries) with the country level padded to the largest country. Within
the rule as is. Two changes serve full Europe: (i) size buckets at the country level (DE/FR with
500–600 nodes against ten countries below 20), as in §2.2 (ii), which removes the ≈ 3–5× padding;
(ii) the Haar-tree sub-cells as further levels (sizes 2…512 inside a country): each level costs
$O(TN)$, $\log_2(600) \approx 9$ levels give $O(TN\log N)$, and they restore the coarse dispatch
atoms the CPU had (`coordinates.md`: "coarse atoms of the dispatch fields are planned as cell
templates"). Selection: cell tables from the partition, carriers drawn on the host; additive /
balanced compensation unchanged. If 9 extra levels per sweep cost too much (each is about one
`cell3` ≈ 0.2 s at full Europe: cheap), thin as in §2.2 (iii).

### 2.4 Dense angle directions (`:tdir*`, `:xpair`, `:tcutw`): keep one per step, move the weight to the Haar pieces

These are within the rule by count and cheap in time (≈ 1–2 s per sweep each at full Europe),
but a site of 2–3·10⁵ entries needs ≈ 10 MB per chain, so rounds hold a handful of sites and a
sweep runs ≈ 1 500 rounds of them; their host draw is $O(E)$ (`tdir_g`) or an $O(N)$ sparse
solve (`tline_dir`, `xpair`'s `reroute!`) per site and chain: $8\,760 \times C$ solves per
call, acceptable. The mixing value of one global direction per step and sweep is small (§3.3).
Redesign: (i) **drop `:xpair`** — the local pairs `:xloc`/`:xlocc` with the ball templates and
compensated leak do its job at bounded cost (pairs.md: 4.7–8× more mixing per µs at 256 nodes);
(ii) **`tcut` atoms at $O(N)$ per step** instead of 8: raise `sparse_pack` to ∝ $N$ and pack by
disjoint node slots into several rounds per class (a round holds ≤ $N/16$ small atoms per step);
the atoms ∝ $c_j^2$ of the frozen mode tables are state-independent, compensation and Jacobian
unchanged; (iii) keep `:tdir` for the learned modes (`amode`) at one per step as the design says,
or thin it to a fraction of the steps per call; (iv) for the wide pieces, let the Haar
expansion go one level deeper (`localize` with the binary-tree atoms inside countries rather
than only component/country/node contrasts) so that fewer pieces land in the wide bucket.

### 2.5 Counts of the local sparse families (`:tcut`, `:xloc`, `:xlocc`, `:sxpair`)

Not a cost problem but the opposite: `sparse_rounds` draws at most `sparse_pack` = 8 sites per
step and class (`sparse.jl:55`), and `sx_rounds` the same for `:sxpair` (`storagepair.jl:46`),
so these families run $O(T)$ moves per sweep whatever $N$ — $1/300$ of the CPU's rates at 4 000
nodes. The rule allows $O(TN)$; the packing by disjoint node slots admits ≈ $N/16$ sites per
step and round. Set `sparse_pack` ∝ $N$ (e.g. $N/4$ draws per step) and let the packer open a
new round when the slots of a step are used up. Cost $O(TN)$ at ≈ 1 µs per site: ≈ 10 s per
sweep at full Europe for the three sparse families together — comparable to `tsoc`.

### 2.6 `:tpot`: buckets, the linear rule, the scatter, even $T$

Within the rule; the problem is a constant of ≈ 250 `gen0` moves per site and the unexplained
1.8× per move. (i) Degree buckets as for `:theta` (`tpot3`, `tpot5`, `tpot`): the global Δ
padding (`family_degree`, `rounds.jl:347-348` pads every non-θ family to the global maximum)
costs each site (Δ+1)G gen columns and Δ lines against (deg+1)G and deg on average
(mean degree 3.75); (ii) the linear rule `:tpotL` once β is learned: no kinks, no Jacobian,
fewer points per column (the adaptive kernel's `tpotL` already exists at rate 0.05); (iii) if
the scatter hypothesis of §1.3 holds, give padded columns a per-site scratch column instead of
column 1 (a column appended to the flat state, `flat2`), which also helps every padded family;
(iv) run with even $T$ (hourly 8 760 is even; the daily 365 is the odd case).

### 2.7 Memory and rounds at scale

With $C$ chains and sites of $e$ entries, a round holds $B \le 2^{25}/(C e)$ sites. Families with
$e \ge 10^5$ (`tdir`, `xpair`, `tcutw`, long storage sites before §2.1) get rounds of a few
sites and thousands of rounds per sweep; the device loop's per-round floor then dominates. Two
options already named in `performance.md` §8: rounds tiled by chain (the loop over chains inside
the round), and Float32 intermediates. After §2.1 only the dense angle families keep large
sites.

## 3. The mixing side

### 3.1 Storage in time: a random walk whose step is set by the end-step headroom

The relevant observation (storage.md, `slong` "Use"): a plateau's step is limited by the power
headroom at its two end steps, whatever its length, so the energy moved per draw is at most
about $k\,\Delta t$ (the unit's rating times the step length) and typically a fraction of it
(the end steps stop at zero discharge of the reservoir or at the clamp of the node's own
dispatchables: 57 % + 17 % of the walk sides in E27). The seasonal coordinate of a reservoir
(summer-to-winter energy $\Delta E$, ≈ 10²–10³ GWh for the large hydro and H₂ units) then
relaxes as a random walk with step $\sigma \lesssim k\Delta t$: $(\Delta E/\sigma)^2$ draws, or
$(\Delta E/\sigma)^2/n_{\rm moves}$ sweeps. Going from daily to hourly steps divides $\sigma$ by
24 and multiplies the relaxation in sweeps by ≈ 600 for the two-end plateaus (`slong`, `sxlong`)
and for every family whose power change is confined to one or two steps (`tsoc`, `spair`,
`sxpair`). E21 measured the hydro level and totals at 1–3 sweeps (τ_int) with `slong` at daily
resolution; the same construction at hourly would be in the hundreds to thousands. This is the
one slow mode whose slowdown with $T$ is quantitative and structural, and it is why §2.1 B
(ramps of $m$ steps: $\sigma \propto m\,k\Delta t$) is a mixing requirement, not an option:
with $m$ = 24 the hourly sampler recovers the daily step, with $m$ = 168 a week's worth.

Dyadic blocks give the multigrid property in time only as long as their amplitude is not
wall-limited: for a quadratic model on a path of $T$ steps, line Gibbs along a hierarchical
(Haar) basis is Gauss–Seidel in that basis, whose condition number in one dimension is bounded
independently of $T$ (the hierarchical-basis preconditioner of Yserentant is optimal in 1-D),
so the relaxation is $O(1)$ sweeps against $O(T^2)$ for nodal coordinates (a diffusion over the
path). The walls replace the quadratic amplitude by the headroom bound above; the hierarchy is
still what makes the count of draws $O(\log T)$ per scale rather than $O(T)$. Hence: keep a full
dyadic set of lengths to $T/2$ (the device stops at 32 = 32 h; the CPU had 128), with the
first-exit interior (§2.1 A) so that a long block costs $O(mG)$ and not $O(L)$, and with ramps.

The battery is a different object at the two resolutions. At daily steps (E32) its slow mode is
the re-dispatch between battery and gas across nodes after the shedding is gone (the score
settles in ≈ 15 sweeps against 5 for the shedding; the state-of-charge of a 6 h battery at a
daily step is an intra-step arbitrage, not a trajectory). At hourly steps the battery's cycle is
resolved (≈ 24 steps), its intra-day modes are the $L \le 32$ blocks and shapes that exist, and
its days decouple because the box pins it near empty or full once a day — so I do not expect a
long slow battery mode at hourly resolution; the coupling that remains is the merit order with
gas and the renewables at each node, where the learned linear compensation (`tsocL`, `sblkL`)
does what pro-rata cannot. The seasonal units (hydro, PHS, H₂) are the slow modes at hourly
resolution, and H₂ (which charges and discharges, walls at the electrolyser/fuel-cell ratings
rather than at zero discharge) will be the slowest.

### 3.2 Space: hierarchy costs polylog, nodal-only costs $O(N)$

For the quadratic part of the target (flows and dispatch coupled through the balances and the
line costs, a Laplacian-like precision on the node graph), line Gibbs along a basis is
Gauss–Seidel for the precision in that basis (Goodman–Sokal 1986; Roberts–Sahu 1997: the
Gibbs sampler's spectral radius equals that of the corresponding Gauss–Seidel iteration). In
the nodal basis (`:theta`, `:gen`, `:tpot`) the condition number of a 2-D-like network grows as
the squared diameter, $O(N)$, so the longest spatial mode relaxes in $O(N)$ sweeps: ≈ 4 000 at
full Europe. In a hierarchical basis (the Haar tree of the partition) it is $O(\log^2 N)$ in two
dimensions (Yserentant 1986), with a cost per sweep of $O(N\log N)$ either way. So "localize to
a hierarchy" costs at most polylog in sweeps while "localize to nodes" costs $O(N)$. This is the
argument for §2.2 (i), §2.3 (ii) and §2.4 (ii): what the full-Europe device sampler lacks is not
the dense directions but the **intermediate levels** (between country and node) of the cell
templates and of the Haar angle atoms, which the CPU had through its basis atoms and which the
device port replaced by coordinates at the finest level plus three cell levels.

Walls (clamps, line limits, zero discharge) break the quadratic picture: a coarse move along a
cell direction is blocked where one of its units sits at a wall. The additive rule (cell
templates, Haar atoms) moves every unit of the cell by the same $t$ and is blocked by the
nearest wall in the cell; the share-preserving rule scales units proportionally so that units at
zero stay at zero and is blocked by the first unit to reach its upper clamp; the learned linear
rule follows the merit order. The practical consequence for the hierarchy: the number of
*effective* coarse draws scales with the fraction of cells without a binding wall, which the
diagnostics of `roadmap.md` §4 (mean move length against the direction's scale, Jacobian
acceptance) measure per family. There is no closed-form rate; the measurements of
`performance.md` §6 (adaptive with learned compensation halves the excess at equal time against
pro-rata) are the empirical version.

### 3.3 What a dense direction buys over its Haar pieces

For a Gaussian target, a Gibbs step along a unit direction $d$ reduces the autocorrelation of
the slow mode $e$ (covariance $\Sigma$) by the overlap $\rho^2 = (d^\top\Sigma e)^2 /
((d^\top\Sigma d)(e^\top\Sigma e))$; $d = e$ decorrelates it in one step. The Haar expansion of
a transport or learned mode keeps ≤ 8 atoms with 90 % of $\|c\|^2$ (`localize`). A pass over
those atoms is block Gauss–Seidel on the 8-dimensional subspace that contains 90 % of the mode,
so the mode's residual autocorrelation after one pass is of the order of the missing 10 % (in
the quadratic idealization), against 0 for the dense draw — at a cost of ≤ 8 sites of
$O(\text{support})$ instead of one of $O(E + NG)$. The pieces also see different walls: a coarse
piece changes flow only across its cut and is compensated at the cut's boundary nodes, so it
is blocked by fewer walls than the full mode, which touches every node. The deviation of the
pieces from the mode matters only where the mode is a precise eigen-direction of the
fluctuation covariance; the learned modes are, but their Haar pieces are relearned with them
(`AM.pieces`). I therefore expect the loss from running the dense families at one site per step
(or none) to be small, provided the pieces run at $O(N)$ per step (§2.4, §2.5) — which they do
not today.

### 3.4 Which slow modes need which families (full Europe hourly)

| slow mode | families | status |
|---|---|---|
| seasonal energy of hydro / PHS / H₂ (year-long) | `slong` + `slevel` + `sxlong` with ramped ends; dyadic `sblk` to $T/2$ | the two-end form is 600× slower at hourly (§3.1): ramps needed; first-exit interior for the cost |
| intra-day and multi-day storage pattern (battery, PHS) | `sblk2…32` (+ learned shapes), `spair`, `tsoc(L)` | present; counts $O(ST)$ |
| country-wide aggregate storage use (the battery/gas score of E32) | `sblkg` at the country level (thinned) + sub-cell levels | present at a cost that does not scale; §2.2 |
| long-wavelength transport (inter-regional flows) | Haar angle atoms at all tree levels (`tcut`/`tcutw` at $O(N)$ per step), cell pairs at intermediate levels, `xlocc` | pieces exist but run at 8 per step; intermediate levels missing on the device |
| country / regional dispatch shares | `cell{q}`, `cellpair{q}` at every tree level | 3 levels only; §2.3 |
| merit order at a node | `pair`, `spair`, learned-rule variants, `dshp{L}` | present |
| shed/dump relaxation from far starts, box repair | `gen0`, `soc`, `theta`, the repair pass | present; cheap |
| capacity–dispatch coupling | Langevin step + following + repair | out of scope here; $O(TN)$ per step |

## 4. Priorities and checks

### 4.1 Prioritised changes for full-Europe hourly

1. **Long storage sites with the first-exit region** (§2.1 A) for `:slong`, `:slevel`,
   `:sxlong(n)` and the plateau profile of long blocks: removes ≈ 80 s per sweep and the
   ≈ 1.6·10⁴ small rounds; exact; a contained change in `slong.jl`/`storagepair.jl` (two masked
   reductions, two breakpoints, the interior columns dropped). Then **ramped ends** (§2.1 B)
   with dyadic $m$: the mixing item that hourly resolution forces.
2. **`:sblkg` on bounded groups** (§2.2): sub-cell groups from the Haar tree with size buckets,
   the country level thinned per call. Removes ≈ 200–400 s per sweep; exact.
3. **Counts ∝ $N$ for the local sparse families** (§2.5) and **`:xpair` dropped** (§2.4):
   restores the CPU's local re-routing and localized transport rates at $O(TN)$; the dense
   `:tdir` kept at one site per step (or thinned).
4. **Intermediate spatial levels**: cell templates and Haar angle atoms at the binary-tree
   levels inside countries, size-bucketed (§2.3, §2.4 iv): the multigrid property in space,
   $O(TN\log N)$.
5. **`:tpot` constant** (§2.6): degree buckets, the linear rule where β exist, the scatter
   padding; decide after check C2/C4.
6. Full dyadic block lengths to $T/2$ (with 1.), even $T$, rounds tiled by chain for the
   remaining large sites, Float32.

### 4.2 Cheap checks (plain arrays, no compile unless stated)

C1. **Plan counts.** Build `plan` on plain arrays for `configs/device40.toml` (T = 365),
`device40_6h` (T = 1 460) and the 256-daily configuration with `families = :all`, `adapt=true`
and a flow basis where available, and print per family: `size(pl.dev[f].on)` (B, R),
`moves_per_sweep(pl)`, `jumpcap(pl, f)`, `round_elements` (entries per site), `gmax(tp)`,
`family_degree`, `block_umax(tp.ctx.groups)`, `ncmax(ci, q)` per level, `maximum(colour_d2(tp))`,
and `tclasses(T)`. Predictions from this note: local families' sites ∝ $NT$; `tdir`/`xpair`/
`cell1` entries ∝ $N$ (and `tdir`'s cap ≫ 16 once a direction source exists); `sblkg` entries
∝ $U_{\max}$ = 14 / 83; `slong` entries ≈ 5.7 $T$; `tcut`/`xloc`/`sxpair` moves ≈ 3–8 $T$
independent of $N$; `tpot` entries +7 % only. (`device/scripts/profile_families.jl` prints the
first three columns; the rest is a ten-line addition.)

C2. **`tpot` and the odd-$T$ classes.** Profile `tpot` (and `tsoc`, `soc`) on the GPU at 40
nodes with $T$ = 365 and $T$ = 730 (12 h), same families, same budget: if the µs per move at
365 exceed those at 730 by ≥ 1.5×, the H5 256-daily factors carry a parity confound. One
`profile_families.jl` run per shape, ≈ 10 min each on the H100 (a campaign step, not local).

C3. **Null `tdir` in H5.** Confirm that the H5 `tdir`/`tdir0` caps of 16 mean zero directions
(`jumpcap(pl, :tdir)` with the H5 setup; or the fraction of sites with $t \ne 0$); then profile
`tdir` with `basis = "flow"` so the source has modes, at 40 × 6 h and 256 × daily, to get the real
per-move cost and its growth (prediction: entries ∝ $E + NG$, per move ∝ $N\log N$ at fixed
occupancy).

C4. **Scatter contention.** Time `scadd4` alone with a `tpot` table (≈ 50 % padded columns →
column 1) against the same table with padded columns redirected to distinct scratch columns;
on arrays it is the same, on the GPU it isolates the atomics. If the 1.0 ms per round halves,
§2.6 (iii) is worth doing for every padded family.

C5. **$N$ alone.** The fast and compensated families at 40 × daily against 256 × daily (same
$T$): per-move costs flat for the local families, `tpot`'s growth then attributable to Δ/$G$ or
occupancy, not to $T$.

C6. **The headroom argument** (a mixing run, cluster): τ_int of the hydro and H₂ seasonal
energy (Q1 − Q3 per unit, as E27) at 40 nodes × 6 h against 40 × daily with the present `slong`
(prediction: ≈ 16× more sweeps at 6 h for the two-end plateaus, $(\Delta t\ \text{ratio})^2$);
then with ramped ends of $m$ = 4 at 6 h (prediction: back to the daily value). This is the one
measurement that decides whether §2.1 B is needed before the hourly runs.

C7. **After 1.–2.**: the full-Europe memory plan per family from C1's entries × sites per round
× $C$, against the 80 GB of an H100 and the 256 MB round budget.

## 5. Summary of the classification

- **Outside the rule (strict):** the CPU's dense transport families `xpair`, `tmode`, `tline`,
  `tmode0`, `tline0`, `amode*`, `tmodeL`, `tlineL` ($0.12$–$1.2\,NT$ moves of $O(N)$ per sweep)
  and the CPU fine-level weather coordinate moves; `tcut`/`acut` on the CPU at risk through the
  wide atoms. None of these forms runs on the device.
- **Within the letter, outside the budget at scale (per-move cost growing with a size that
  grows with $N$ or $T$):** `:sblkg{L}` ($U_{\max}$ ∝ nodes of the largest country; ≈ 200–400 s
  per sweep at full Europe hourly), `:slong`/`:slevel`/`:sxlong` ($O(T)$ per site; ≈ 80 s and
  ≈ 10⁴ rounds).
- **Within the letter by design (one dense move per step):** `:tdir*`, `:xpair`, `:tcutw`,
  `:cell1`/`:cellpair1`: ≈ 1–2 s each at full Europe, large sites (memory), low mixing value
  per cost for the first two.
- **Within, with large constants:** `:tpot` (≈ 250 `gen0` moves per site; unexplained 1.8×
  per move between the H5 shapes), the dyadic `:sblk` set.
- **Within and cheap:** everything else — but `:tcut`, `:xloc(c)`, `:sxpair` run $O(T)$ instead
  of $O(TN)$ moves per sweep (a mixing deficit at scale, not a cost).
- **Missing for mixing at full Europe hourly, independent of cost:** ramped ends for the
  seasonal storage moves (the headroom-bounded random walk, ×600 at hourly), and the
  intermediate spatial levels (polylog against $O(N)$ relaxation).

## 6. Redesign A built (2026-11-18)

§2.1's Redesign A is in the device code: `:slong`, `:slongL`, `:slevel`, `:sxlong`, `:sxlongn` draw
in the first-exit region $R$, a site holds its two end steps and the two ends of $R$ (masked
reductions over the raised instants), a site with a raised instant outside its box stays at
$t = 0$ and is counted by a third guard (`box`). The line sampler takes hard bounds per site in both
forms (`linelim`); the description is in [system/moves/storage.md](system/moves/storage.md)
("Device: the first-exit region") and [system/device.md](system/device.md) §3; the checks in
`device/test/test_firstexit.jl`. Ramped ends (B) and A′ are not built.

**Plan counts** (`device/scripts/plan_counts.jl`, heuristic capacities, the H15 starts, 4 chains,
256 MB, the GPU's form choice; before: `campaigns/H15/plan_counts/` at c2d6b8c with every family,
after: `FAMILIES=slong,slevel,sxpair,sxlong,sxlongn`). Entries per site before the cap / cap, or the
dense form's points × columns where `plan` now chooses it:

| family | 40 × 24 h | 40 × 6 h | 40 × 1 h | 256 × 24 h |
|---|---|---|---|---|
| `slong` before | 7 696 / 2 185, 96 rounds × 40 | 30 691 / 8 658, 96 × 40 | 183 991 / 51 907, **128 × 20** (split) | 7 696 / 2 299, 96 × 256 |
| `slong` after | 75 entries; dense 65 × 10 (650 elements), 96 × 40 | the same | the same, 96 × 40 | the same, 96 × 256 |
| `slevel` before → after | 7 666 / 2 239 → 3 (dense 5 × 0: uniform on R) | 30 661 → 3 | 183 961 → 3 | 7 666 → 3 |
| `sxlong` before → after | 22 715 / 4 087 → 1 663 / 690 | 86 225 / 17 449 → 1 663 / 661 | 509 625 / 105 388 → 1 663 / 643 | 22 843 / 4 915 → 1 791 / 666 |
| `sxlongn` before → after | 19 067 / 4 321 → 193 / 75 | 76 007 / 17 545 → 193 / 76 | 455 607 / 93 982, **28 × 5** → 193 / 79, 8 × 16 | 19 075 / 4 558 → 201 / 76 |

The entries no longer depend on $T$; `sxpair` is unchanged (1 661). What remains of an `:sxlong`
site is the pair's ball template at two steps (16 node slots × lines and generators), bounded in
$T$ and $N$.

**Seconds per sweep of `:slong`** (Julia arrays, login01, 4 threads, 4 chains, the H15 start, 96
rounds × 40 sites): 40 × 24 h 40.2 s → 1.67 s; 40 × 6 h 148.5 s → 2.28 s. Before: the full-cycle
sites (`device/test/firstexit_ref.jl`) built, drawn in the slope-jump form with the H15 cap,
Jacobian step and slot changes; after: `do_round` with the commit. The remaining growth with $T$
is the $O(L)$ reads and writes of the raised instants.

**Box-guard rate** (sites held at $t = 0$ by the box guard / sites, 4 chains, the H15 start, the
fast families and the five, arrays, no redraws):

| shape, sweep | `slong` | `slevel` | `sxlong` | `sxlongn` |
|---|---|---|---|---|
| 40 × 24 h, sweep 1 | 35 % | 50 % | 46 % | 51 % |
| 40 × 24 h, sweep 10 | 9 % | 17 % | 16 % | 9 % |
| 40 × 24 h, sweep 30 | 12 % | 21 % | 22 % | 15 % |
| 40 × 6 h, sweep 1 | 19 % | 31 % | 24 % | 21 % |
| 40 × 6 h, sweep 10 | 16 % | 26 % | 24 % | 17 % |

The start has no instant outside its box; the `:soc` atoms of the first sweep put them there (the
fast families alone leave 2 022 of 170 820 instants outside after 10 sweeps at 40 × 24 h; with the
long families 1 821; 1.1 % of all storage instants, outside by a median 0.5 % of the energy
capacity, 90 % quantile 2 %, largest 11 %). Among the long-range units those with the most instants
outside are small ones (168 h, $\eta_{in}$ = 0.8, 2–13 MW of capacity, up to 36 of 1 460 chain-instants):
the box penalty's slope $\beta c_{viol}(k + \kappa_0) h$ per unit of $e$ is weak for a unit of a few
MW. A plateau over such a unit is skipped whenever its interval holds one of these instants. Whether this matters for mixing is a question for the runs (the large hydro and
PHS units carry the seasonal modes); A′ above (up to $K$ instants outside) is the remedy if it does.

## 7. Redesign of §2.2 built (2026-11-18)

§2.2 is in the device code: the cell–class aggregate blocks run on the cells of every storage class's
partition tree, in size buckets, at a budget. Description in
[system/moves/storage.md](system/moves/storage.md) ("Device: cell–class aggregates on the partition
tree") and [system/device.md](system/device.md) §4; checks in `device/test/test_sblkg.jl`.

- **Levels.** Per storage class the tree of its own field basis (`haar_basis(E.parts, support; edges)`
  on the class's nodes): every cell with at least two units, from pairs of nodes inside a country up
  to the class's whole network, including the bisections between countries above the country level
  (the tree has them: the partition's top cell is the network, its children the countries, bisected
  along the Fiedler order). At 40 nodes 113 groups (4 whole-network, 26 between countries, 19
  countries, 64 inside), at 76 nodes 239 (4, 84, 37, 114), at 256 nodes 628 (4, 27, 32, 565). The
  country groups are the former groups of two or more units (checked).
- **Buckets.** Widths the powers of two; padding per bucket 1.00–1.60 at 40 nodes, 1.00–1.68 at 76,
  1.00–1.52 at 256 (below 2× per group by construction, so also at 4 000 nodes). Families per form:
  6 buckets × 5 lengths = 30 at 40 nodes, 35 at 76, 40 at 256, about 60 at 4 000 (widest group a
  class's whole network, 4 096). Compile on the CPU backend 11–20 s per family once the process has
  compiled the traced code (the first 185–196 s); before 5 families.
- **Budget.** `storage_group_budget` ρ = 2: per length the aggregates hold ρ·S·(blocks) padded
  unit-blocks, split equally among the buckets. Sites per sweep at 40 × 24 h, L = 2: 3 510, 1 755,
  878, 439, 219, 110 for widths 2 … 64; at L = 32: 195 … 6. The widest bucket gets O(T) sites.
- **Rounds.** First-fit packing of the drawn (group, block) pairs, no shared node in the same or
  adjacent blocks, the shape fixed per family by trial packings with a 10 % headroom: 2–5 rounds per
  family. A first version without the headroom missed up to 5 % of the sites of single-round
  families at 256 nodes in later draws; with it 3 of 541 410 in ten draws per family.
- **A latent bug found on the way.** `probe_rows` (and the row slicers of `test_comp.jl`,
  `test_firstexit.jl`, `test_jump.jl`) sliced every table field whose first dimension equals the
  site count, so a family with B = L + 1 sites per round got its profile table W cut to L rows
  (`:sblkg32u4` with 33 sites); fixed by `site_rows`, which skips the static tables.
- **Root guard of the LINEAR aggregates.** With four kept roots the root guard held 0.3–6 % of the
  sites at 40 × 6 h with all terms, more the wider the group (the former country sites 0.04–0.17 %);
  the LINEAR aggregates keep six (`nroots`), none held, at 1.29× the entries. The share-preserving
  aggregates held none with four.

**Plan counts** (`device/scripts/plan_counts.jl`, `FAMILIES=blocks`, the H15 starts and configs,
heuristic capacities, 4 chains, 256 MB, the GPU's form choice; before: `campaigns/H15/plan_counts/` at
c2d6b8c). Sites × slope-jump entries per chain and sweep of the aggregates against the one-unit
`:sblk{L}` set, in parentheses weighted by the cap instead of the entries, and the rounds per sweep:

| shape | one-unit `:sblk` | aggregates before | after | rounds before → after |
|---|---|---|---|---|
| 40 × 24 h | 8.8·10⁶ | 3.55·10⁷: 3.97× (2.39×) | 1.74·10⁷: 1.98× (1.05×) | 40 → 98 |
| 40 × 6 h | 3.66·10⁷ | 1.48·10⁸: 4.06× (2.39×) | 7.26·10⁷: 1.99× (1.05×) | 68 → 95 |
| 40 × 1 h | 2.21·10⁸ | 8.95·10⁸: 4.05× (2.33×) | 4.40·10⁸: 1.99× (1.06×) | 316 → 210 |
| 76 × 24 h | 1.84·10⁷ | 9.75·10⁷: 5.26× (3.10×) | 3.62·10⁷: 1.97× (1.01×) | 48 → 93 |
| 256 × 24 h | 4.87·10⁷ | 2.17·10⁸: 4.55× (2.57×) | 9.41·10⁷: 1.93× (1.07×) | 90 → 82 |

Entries per site after: 217 per 2 units at L = 2 (the one-unit site 109), up to 6 913 (64 units,
L = 2) and 76 033 (64, L = 32) at 40 nodes, 304 129 (256 units, L = 32, cap 56 458, 6 sites per
sweep) at 256 nodes; before the largest was 16 633 at 40 nodes and 98 605 at 256 (the country groups
padded to 14 and 83 units). The entries per padded unit-step equal the one-unit site's, so the
after-ratio is the budget ρ whatever N and T.

**Extrapolation to 4 000 nodes hourly** (S ≈ 11 000, 33 countries, the largest 600 nodes; scaled
from 256 × 24 h: one-unit sites ∝ S·T, former sites ∝ country–class groups (35 → 132) × T, former
entries ∝ the largest country (83 → 600)): one-unit set 2.0·10¹⁰ sites × entries per chain and sweep;
the former aggregates 1.4·10¹¹ (7.0×, padded to 600 units, per move O(N)); after 4.1·10¹⁰ (2.0×, by
construction; cap-weighted about 1.05×), per move bounded by the bucket width, the dense buckets at
O(T) sites. With §1.4's 25 s per sweep for the one-unit blocks at full Europe, the aggregates come to
about 25–50 s (cap- and entry-weighted) instead of 200–400 s.

**Seconds per sweep on plain arrays** (login01, 4 threads, 4 chains, the H15 start of 40 × 24 h, the
GPU's forms and caps, one sweep after a warm-up): the former five country families 79.4 s (40
rounds), the tree aggregates 35.9 s (30 families, 98 rounds), for reference the one-unit set 34.8 s.
The GPU time per sweep is not measured: the round count rose from 40 to 98 at 40 nodes (and fell
from 90 to 82 at 256), and the per-round floor of the device loop may take part of the gain at the
small sizes.

## 8. Host work per device call: the site redraws (2026-11-18, profile only)

**Status: profiled, fix not built** (the session was wound down after the profile). Between device
calls the drivers redraw the sites of every family with random sites (`DV.redraw_tables`,
`device/src/sources.jl`: `family_rounds`, then `host_table` with `site_cols` per site, then
`device_table`) and upload them; `opmix_device.jl` computes the redraw on a host thread during the
device calls, converts and uploads it on the main thread (`R(rd)`), every `REDRAW_EVERY` = 10 sweeps.
H16 (at 3f0374e, before the tree aggregates) measured 4.6 s per call daily and 112 s hourly at 40
nodes on the GPU node, against 62 s of device time for the ten hourly sweeps a call serves.

**Measurement.** `device/scripts/redraw_profile.jl` (set-up path of `opmix_device.jl`; a copy of
`plan` and of the loop of `redraw_tables` with timings per family and stage, the same stream
consumption): login01, plain arrays, 4 threads, at b77dc71 (the code of f348935, with the tree
aggregates), the H15 configs `t40_24h`, `t40_6h`, every family the model admits (`device_families`,
60 and 62 families, 50 of them redrawn), heuristic capacities, 4 chains, 256 MB, the GPU's form
choice. One warm-up redraw, then the measured one. 40 × 1 h and 256 × 24 h were not measured.

| per redraw call | 40 × 24 h | 40 × 6 h | ratio |
|---|---|---|---|
| sites redrawn | 134 450 | 535 190 | 3.98 |
| drawing (`family_rounds`) | 0.21 s | 0.86 s | 4.1 |
| shuffle and chunking | 0.002 s | 0.006 s | |
| `host_table` (`site_cols` per site) | 1.92 s | 8.13 s | 4.2 |
| shape and commitment check | 0.004 s | 0.009 s | |
| `device_table` | 0.04 s | 0.11 s | |
| sum of the stages | 2.18 s | 9.12 s | 4.2 |
| `redraw_tables` itself, warm / first call for a new plan | 2.2 s / 7.3 s | 9.5 s / 14.8 s | |
| allocation | 2.2 GB | 8.7 GB | 4.0 |
| device tables (the upload) | 178 MB | 630 MB | 3.5 |

By family group (all stages; µs per site at 6 h; the share is the same at both shapes within 2 %):

| group | 40 × 24 h | 40 × 6 h | share | µs per site | upload 6 h | columns per site |
|---|---|---|---|---|---|---|
| one-unit blocks `sblk2` … `sblk32` | 0.72 s | 3.07 s | 34 % | 19 | 147 MB | 54–354 |
| cell carriers `cell1–3`, `cellpair1–3` | 0.47 s | 1.91 s | 21 % | 15 | 44 MB | 8–481 |
| tree aggregates `sblkg{L}u{U}` (30) | 0.38 s | 1.74 s | 19 % | 32 | 225 MB | 106–22 530 |
| `spair0` | 0.33 s | 1.44 s | 16 % | 8 | 30 MB | 16 |
| `xloc`, `xlocc`, `xpair` | 0.13 s | 0.54 s | 6 % | 58 (draw 25) | 68 MB | 747–1 851 |
| `sxpair`, `sxpairn`, `sxlong`, `sxlongn` | 0.08 s | 0.31 s | 3 % | 49 | 25 MB | 88–8 413 |
| `slong` | 0.05 s | 0.11 s | 1 % | 58 | 91 MB | 770 → 2 960 (2T + 40) |

The single largest families at 6 h: `sblk2` 1.52 s (85 176 sites), `spair0` 1.44 s (170 820),
`cellpair3` 0.89 s (of it 0.33 s drawing: the pair list is built per site), `sblk4` 0.80 s,
`cell3` 0.53 s.

**Reading.**

- The guess that the $O(T)$ per-site tables of the long-range storage families dominate is wrong at
  these shapes: `slong` and `sx*` are 1–4 % of the time (`slong` at 1 h: about 0.6 s). They are
  the largest tables per site (`slong` 91 MB at 6 h, 14 % of the upload, about 550 MB at 1 h) and
  the only ones whose bytes per site grow with $T$; that matters for the upload, not for the time.
- The time is the generic table path: `host_table` is 89 % at both shapes, at a constant 15–30 µs
  and about 16 KB of allocation per site (a `NamedTuple` of vectors per site from `site_cols`, a
  `Dict` of arrays, type-unstable `Vector{Vector{Tuple}}` rounds). The redraw is already linear in
  the sites (4.0× the sites, 4.2× the time from 24 h to 6 h), but the families that redraw every
  site — one site per (unit, step) or (unit, block): `sblk{L}`, `spair0`, `cell{q}`,
  `cellpair{q}`, and the aggregates at about twice the one-unit unit-blocks — redraw $O(TN)$ sites
  per call. Extrapolated to 40 × 1 h (6× the sites of 6 h): about 55 s per call on 4 login-node
  threads; H16 measured 112 s in the driver (the 24 h figure is also about 2× the bench: the driver's
  heap of 26–66 GB makes the allocation per call (8.7 GB at 6 h, about 50 GB extrapolated to 1 h) expensive to collect, and the redraw thread
  shares the host threads with the threaded observables). The target of a few seconds per call at
  1 h therefore needs the constant per site down by about 10×, to 1–2 µs, and no allocation per site.
- The draws are cheap (9 %) except where a source does $O(N)$ work per drawn site: `sparse_source`
  (`:xloc`, `:xlocc`) and `sx_source` loop over every line per site to collect the far ends of the
  moving lines (25 µs per site at 40 nodes; grows with the line count at 256 nodes and beyond), and
  `cell_rounds` builds the carrier pair list per site. These break the scaling rule on the host.
- The upload is about 1.2 KB per site (Int64 index columns): 178 MB daily, 630 MB at 6 h, about
  3.8 GB per call extrapolated to 1 h. Its conversion and transfer (`R(rd)` in `opmix_device.jl`,
  on the main thread, not overlapped) were not timed here; the GPU campaign should.
- The first call of `redraw_tables` for a new plan costs about 5 s more (compilation of the
  50-field result types, whose `meta` type parameters hold the plan's caps); once per run.

**Plan build** (6 h, process warm: the families' array kernels were compiled by the 24 h plan
before it): 232 s, 553 GB allocated. `jump_cap` 168 s (73 %: the slope-jump entries of up to
`PROBE_SITES` = 4 096 sites in three rounds per family on host arrays, 3–10 s per family; the
widest aggregates, `xloc`, `xlocc`, `sxpair`, `tpot` the largest), the form probe (`build` of 64
sites, `dense_size`, `jump_size`) 43 s (19 %, 1–4 s per wide aggregate), `host_table` 15 s, the
memory split 4 s, the schedule 1 s (that run scheduled family by family, which gives `:gen` and
`:pair` their unsplit unit lists; the committed script makes one schedule call, as `plan`). At 24 h: 358 s as the first plan in the process, 66 s warm
(`jump_cap` 43 s, the form probe 19 s, `host_table` 3 s; 161 GB allocated), so about 290 s of the
first is compilation of the families' array kernels (H16: 50 s with the precompile workload). The
plan's compute grows about 3.5× from 24 h to 6 h, mostly in `jump_cap`. Host memory after the 6 h plan: live
heap 2.2 GB, maxrss 6.9 GB; the plan's host tables 0.79 GB and device tables 0.87 GB, both ∝ $T$
(about 5 GB each at 1 h); the redrawn tables 0.63 GB per call at 6 h. What brings the hourly opmix
driver to 66 GB was not measured (the observables and the GC headroom of the allocation per redraw
are the suspects).

**What to do first** (in this order; each keeps the drawn sites bitwise, the draw stage and its
stream consumption unchanged):

1. Per-family table fillers for the redrawn families in place of `host_table`/`site_cols`: write the
   index columns of each site directly into preallocated (B, ·, R) arrays kept with the plan and
   reused across calls, from concretely typed site lists, no allocation per site. Start with
   `block_cols` (`sblk{L}`, `sblkg{L}u{U}`: 53 % together), `spair0`/`spair`, `cell_cols`,
   `cellpair_cols` (21 %). Check: the tables bitwise equal to `host_table`'s for the same rounds
   (keep the old path in the test), `check_conflicts`, `test_redraw.jl`, `test_sblkg.jl`.
2. Build the tables of the families in parallel after the sequential draws: the draws consume the
   stream family by family, the table build reads no random numbers, so the sites stay the same.
3. Precompute the node slots and far ends per (node, partner) of `sparse_source` and `sx_source`
   once (they depend on the network only), and the carrier pairs per cell in `cell_rounds`.
4. Only then the upload: Int32 index columns, or (the option of computing on the device) the
   columns of the block and long-range families from their O(1) site data — block columns are
   colτ(b0 + j, s), `slong`'s `ce0`/`wa` follow from (s, a, L) — which removes the host work and the
   upload of those families; the array form stays the definition, and the old tables are kept in a
   test as the reference.
