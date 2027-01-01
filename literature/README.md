# Literature: n log n sampling and what is near our problem

49 papers from arXiv (2026-12-22 to 24). The PDFs are not versioned; `ids.txt` lists arXiv id and file name (`https://arxiv.org/pdf/<id>`). What they give for the dispatch is worked out in [../theory/](../theory/README.md).
**Read**: C = the statements and the proof used were read closely; S = the statement used was read; A = abstract, or skimmed only, not relied on in a proof.

## Exchange walks with one conservation law (the "n log n proofs")
| paper | gives | read |
|---|---|---|
| A. Smith 2014, [1107.5829](https://arxiv.org/abs/1107.5829) | pair Gibbs sampler on the simplex: total variation mixing in at most a constant times n log n, not before (1−C) n log n (Theorem 1.1). Coupling. The analogy the ladder started from | S |
| A. Smith 2011, [1108.5415](https://arxiv.org/abs/1108.5415) | Gibbs samplers on simplex-like state spaces, narrower matrices | A |
| Caputo 2008, [0807.3415](https://arxiv.org/abs/0807.3415) | spectral gap of binary collision (Kac-type) models from the case N = 3 in one step (Theorem 1.1) | S |
| Caputo, Labbé, Lacoin 2019, 2020, [1904.01088](https://arxiv.org/abs/1904.01088), [2007.10108](https://arxiv.org/abs/2007.10108) | *adjacent* exchanges on the simplex / convex gradient interfaces: diffusive, N² log N, cutoff. Why neighbour exchanges alone fail | A |
| Barthe, Milman 2012, [1202.5318](https://arxiv.org/abs/1202.5318) | spectral gaps of conservative spin systems by transference | A |
| Pillai, Smith 2015, 2016, [1507.08554](https://arxiv.org/abs/1507.08554), [1605.08122](https://arxiv.org/abs/1605.08122) | Kac's walk on the sphere in n log n; walks with more constraints (SO(n)): polynomial bounds only. More conservation laws make it much harder | A |

## Gibbs samplers for log-concave targets
| paper | gives | read |
|---|---|---|
| **Ascolani, Lavenant, Zanella 2024, [2410.00858](https://arxiv.org/abs/2410.00858)** | entropy contraction 1 − 1/(κ\*M) of the coordinate-block Gibbs sampler (Theorem 3.2). **Extended to arbitrary overlapping subspaces in theory/01** | C |
| Wadia 2024, [2412.17899](https://arxiv.org/abs/2412.17899) | mixing time of Gibbs for strongly log-concave targets | A |
| Secchi, Zanella 2025, [2509.26175](https://arxiv.org/abs/2509.26175) | Metropolis steps instead of exact draws: gap of order 1/(κd) | A |
| Goyal et al. 2025, [2506.22258](https://arxiv.org/abs/2506.22258) | conductance of Gibbs samplers from isoperimetry | A |
| Laddha, Vempala 2020, [2009.11338](https://arxiv.org/abs/2009.11338) | coordinate hit-and-run on convex bodies: polynomial, far from n log n | A |
| Qin, Wang 2022; Qin, Ju, Wang 2023, [2208.11299](https://arxiv.org/abs/2208.11299), [2312.12782](https://arxiv.org/abs/2312.12782) | spectral telescope; hybrid Gibbs against exact Gibbs | A |
| Lee, Shen, Tian 2020, [2010.03106](https://arxiv.org/abs/2010.03106) | composite targets, restricted Gaussian oracle | A |
| Caputo, Menz, Tetali 2014, [1405.0608](https://arxiv.org/abs/1405.0608) | approximate tensorisation of entropy (weak dependence) | A |
| Chen, Eldan 2022, [2203.04163](https://arxiv.org/abs/2203.04163) | localization schemes for mixing bounds | A |

## Multilevel methods
| paper | gives | read |
|---|---|---|
| Kazashi, Müller, Scheichl 2024, [2407.12149](https://arxiv.org/abs/2407.12149) | multigrid Monte Carlo for Gaussian fields: convergence independent of the grid size | A |
| Grabenstein, Pinn 1992, [hep-lat/9207003](https://arxiv.org/abs/hep-lat/9207003) | acceptance of coarse moves in multigrid Monte Carlo: the energy of the coarse shape decides (the design rule for cells) | A |
| Fox, Parker 2015, [1505.03512](https://arxiv.org/abs/1505.03512) | Gibbs samplers as linear solvers, accelerated | A |
| Jiang, Park, Xu 2025, [2507.01415](https://arxiv.org/abs/2507.01415) | randomised subspace correction for convex *optimisation*, arbitrary decompositions: the counterpart of Theorem 1 | A |

## Strongly log-concave distributions (hard walls)
| paper | gives | read |
|---|---|---|
| **Cryan, Guo, Mousa 2019, [1903.06081](https://arxiv.org/abs/1903.06081)** | bases-exchange walk: modified log-Sobolev constant ≥ 1/r, so r log r-type mixing (Theorem 1) | S |
| **Brändén, Huh 2019, [1902.03719](https://arxiv.org/abs/1902.03719)** | Lorentzian polynomials; M-convex functions give them (Theorem 3.14) | S |
| Anari et al. 2020, [2004.07220](https://arxiv.org/abs/2004.07220) | log-concave polynomials IV: tight mixing, fast implementations | A |
| Brändén, Leake, Pak 2020, [2008.05907](https://arxiv.org/abs/2008.05907) | Lorentzian polynomials of contingency tables (transport polytopes) | A |

## Geometry of linear programs, moves of more than two units
| paper | gives | read |
|---|---|---|
| **Ekbatani, Natura, Végh 2021, [2108.03616](https://arxiv.org/abs/2108.03616)** | circuit imbalance measures: sign-consistent decompositions (Lemma 2.1), tableau entries (Prop. 3.1), value 1 for regular spaces (Theorem 3.4). Used in theory/05 | S |
| Dadush et al. 2021, [2111.07913](https://arxiv.org/abs/2111.07913) | circuit diameter of polyhedra in terms of the imbalance | A |
| Anari et al. 2021, [2106.04105](https://arxiv.org/abs/2106.04105) | entropic independence; modified log-Sobolev inequalities for fractionally log-concave laws when several blocks are exchanged at once (Theorem 5) | S |
| Alimohammadi et al. 2021, [2102.02708](https://arxiv.org/abs/2102.02708) | fractional log-concavity, sector stability | A |
| Stanley, Windisch 2016, [1605.08386](https://arxiv.org/abs/1605.08386) | heat-bath walks on lattice points of polytopes with Markov bases: expander in fixed dimension | A |

## Barriers and auxiliary variables: sampling polytopes like an interior-point method
| paper | gives | read |
|---|---|---|
| **Gu, Shi, Tian, Yang 2026, [2610.23775](https://arxiv.org/abs/2610.23775)** | uniform law on a polytope with m limits in Õ(m) rounds with an auxiliary variable per limit; the Poincaré constant 16 m in the metric of the logarithmic barrier (Lemma 3, Remark 2 for log-concave laws). **Basis of theory/08** | S |
| Gopi et al. 2023, [2302.06085](https://arxiv.org/abs/2302.06085) | the proximal sampler with other geometries than the Euclidean one | A |
| Chen, Chewi, Salim, Wibisono 2022, [2202.06386](https://arxiv.org/abs/2202.06386) | the Gaussian proximal sampler under a Poincaré inequality (Theorem 4); used for Prop. 6 of theory/08 | S |
| Kook, Vempala 2023, [2307.12943](https://arxiv.org/abs/2307.12943) | Dikin walks and cooling for log-concave laws with barriers | A |
| Chewi et al. 2020, [2005.09669](https://arxiv.org/abs/2005.09669) | Newton–Langevin diffusion: a rate that does not depend on the target, by Brascamp–Lieb | A |
| Daitch, Spielman 2008, [0803.0988](https://arxiv.org/abs/0803.0988) | the linear systems of interior-point methods for flow networks with gains in near-linear time (Theorem 4.5) | S |

## Langevin and geometry: the other route
| paper | gives | read |
|---|---|---|
| **Chen, Cheng, Niles-Weed, Weare 2024, [2408.13115](https://arxiv.org/abs/2408.13115)** | unadjusted Langevin with sparse interactions: the largest per-coordinate error is dimension-free up to logarithms, exponent of the condition number grows with the growth rate of the graph (Theorem 2.4) | S |
| Lacker, Zhou 2025, [2509.08619](https://arxiv.org/abs/2509.08619) | the same in relative entropy, weaker convexity assumptions | A |
| Cui, Tong, Zahm 2024, [2410.11771](https://arxiv.org/abs/2410.11771); Tong, Morzfeld, Marzouk 2019, [1908.09429](https://arxiv.org/abs/1908.09429) | locality of marginals; MALA within Gibbs for local targets | A |
| Klartag 2023, [2303.14938](https://arxiv.org/abs/2303.14938) | KLS up to √log n: a log-concave law with unit covariance has a Poincaré constant O(log n), without smoothness | A |
| Kook et al. 2022, [2202.01908](https://arxiv.org/abs/2202.01908), [2210.07219](https://arxiv.org/abs/2210.07219) | Riemannian HMC with a barrier in polytopes: rates that do not depend on their shape, polynomial in the dimension | A |
| Beskos et al. 2010, [1001.4460](https://arxiv.org/abs/1001.4460) | Hamiltonian Monte Carlo in high dimension: step size $n^{-1/4}$ for independent coordinates, best acceptance 0.651 (theory/19) | A |
| **Chen, Gatmiry 2023, [2304.04724](https://arxiv.org/abs/2304.04724)** | Hamiltonian Monte Carlo with accept test: about $n^{1/4}$ gradients from a warm start, if the second derivative changes little in the Frobenius norm (Theorem 1, Corollary 1, Lemma 3). Carries Theorem 14 of theory/20 | S |

## Line expansion
| paper | gives | read |
|---|---|---|
| Neumann, Brown 2019, [1907.10548](https://arxiv.org/abs/1907.10548) | heuristics for line expansion with impedances updated between linear programs, PyPSA's procedure; within 1.5 % of an exact formulation in a German case | S |
| Degleris, El Gamal, Rajagopal 2024, [2404.01255](https://arxiv.org/abs/2404.01255) | network expansion by gradients through the dispatch; not convex; lower bounds from a relaxation | S |

## Two temperatures: the capacity step
| paper | gives | read |
|---|---|---|
| **Stoltz, Vanden-Eijnden 2018, [1708.08800](https://arxiv.org/abs/1708.08800)** | temperature-accelerated molecular dynamics, the scheme of our capacity step: exponential convergence at nearly the rate of the averaged dynamics (Theorem 2), error of the stationary law linear in the ratio of speeds (Theorem 3); smooth, compact, constants not explicit | S |
| A multiscale perspective on maximum marginal likelihood estimation 2024, [2406.04187](https://arxiv.org/abs/2406.04187) | slow and fast Langevin with bounds uniform in time under strong convexity | A |

## Solvers for energy system models (for theory/16)
| paper | gives | read |
|---|---|---|
| Rehfeldt et al. 2022, [EJOR 296, 60–71](https://ideas.repec.org/a/eee/ejores/v296y2022i1p60-71.html); [2412.07731](https://arxiv.org/abs/2412.07731); [2603.03498](https://arxiv.org/abs/2603.03498) | PIPS-IPM++: parallel interior-point solver for linear programs in blocks with a linking part; energy system models; more than 10⁹ nonzeros | A |
| Wetzel, Cao, Sasanpour 2025, [SEGAN 44, 101893](https://elib.dlr.de/222279/1/1-s2.0-S2352467725002759-main.pdf) | PIPS-IPM++ on REMix models: about ten times faster than a generic interior-point solver; the number of capacity decisions drives the effort | A |
| Kardoš, Kourounis, Schenk 2019, [1907.05420](https://arxiv.org/abs/1907.05420) | interior-point methods that use the structure of many periods and storage | A |
| Bubeck, Eldan 2014, [1412.1587](https://arxiv.org/abs/1412.1587); Chewi 2021, [2112.10947](https://arxiv.org/abs/2112.10947) | the entropic barrier is self-concordant with parameter n | A |
| Survey 2025, [2506.02174](https://arxiv.org/abs/2506.02174); cuPDLP 2023, [2311.12180](https://arxiv.org/abs/2311.12180) | first-order methods for linear programs on GPUs | A |
| Bizeul, Klartag, Lehec 2026, [2610.05474](https://arxiv.org/abs/2610.05474); Balasubramanian, Kasiviswanathan 2026, [2610.07728](https://arxiv.org/abs/2610.07728); Song, Zhang 2026, [2610.01447](https://arxiv.org/abs/2610.01447) | reported proofs of the conjecture of Kannan, Lovász and Simonovits: Poincaré constant of an isotropic log-concave law bounded for every dimension (second paper: by 25) | A |
| Klartag 2012, [1208.1125](https://arxiv.org/abs/1208.1125) | convex $\psi$ on a cube of side $\ell$ with $\partial_{ii}\psi\le M$: concentration and logarithmic Sobolev constants without the dimension, $e^{\mathcal O(M\ell^2)}$; better than exponential is impossible in general. Nearest known result to theory/44 §44.5 | theorem 1.1 and introduction; the form for the variance from a summary |
| Brøndsted, Rockafellar 1965, Proc. AMS 16, 605–611; Grisvard 1985, Elliptic Problems in Nonsmooth Domains; Nesterov, Nemirovskii 1994 | near-minimisers are exact minimisers of a tilted function nearby; two derivatives on convex domains; path following (used in theory/44) | from memory |
| Klartag, Lehec 2022, [2203.15551](https://arxiv.org/abs/2203.15551) | the same up to powers of logarithms; Lemma 5.2: covariance along a Gaussian observation process | A |
| Dario 2024, [2302.00547](https://arxiv.org/abs/2302.00547) | random surfaces with a potential of the slope that may be flat on an interval but grows outside: variance of the height at most $C\ln L$ in the plane; heat kernels in degenerate environments, Efron's theorem. Flows with free loops are such surfaces (theory/31 §31.7) | introduction and outline of the proof |
| Magazinov, Peled 2022, [2006.05393](https://arxiv.org/abs/2006.05393) | the inequality of Brascamp and Lieb with a median in place of the mean; how log-concave a marginal is, usable with hard limits | theorems and introduction |
| Klartag 2011, [1104.2791](https://arxiv.org/abs/1104.2791) | moment maps: a convex function whose gradient carries $e^{-\psi}$ to a given law; inequalities of Poincaré's type from the curvature of its Hessian metric; the simplex exactly (theory/31 §31.23) | introduction and §3 |
| Kolesnikov 2012, [1201.2342](https://arxiv.org/abs/1201.2342); Klartag, Kolesnikov 2014, [1402.2636](https://arxiv.org/abs/1402.2636) | curvature of the Hessian metric of a transport between two laws, Cor. 4.2: $\frac14Q+\frac12\nabla^2V+\frac12g\nabla^2Wg$ (used in 31 §31.23) | introduction and §4; abstract |
| Chen 2026, [2608.28566](https://arxiv.org/abs/2608.28566) | random walks in the ellipsoids of a weighted barrier need about $d^2$ steps on a polytope; good behaviour of the metric only where the law has its mass | abstract and introduction |

## Long time scales: REMIND, its couplings, pathways (31 December 2026, for theory/39)
| paper | gives | read |
|---|---|---|
| Gong et al. 2023, [GMD 16, 4977](https://gmd.copernicus.org/articles/16/4977/2023/) | REMIND with the hourly model DIETER: exchange of market values and capacity factors; consistency with one optimum for a reduced case, convergence not proved | S |
| Odenweller et al. 2026, [Prog. Energy 8, 025001](https://doi.org/10.1088/2516-1083/ae3ffe), [2510.04388](https://arxiv.org/abs/2510.04388) | REMIND with PyPSA-Eur, Germany, 4 nodes, one weather year | S |
| Baumstark et al. 2021, [GMD 14, 6571](https://gmd.copernicus.org/articles/14/6571/2021/) | REMIND2.1, the model description | A |
| Böhringer, Rutherford 2006, [ZEW 06-007](https://madoc.bib.uni-mannheim.de/1222/) | economy and energy system solved in turns, with a fitted demand function | A |
| Zeyen, Victoria, Brown 2023, [2205.11901](https://arxiv.org/abs/2205.11901) | endogenous learning in a European pathway | A |
| Schricker et al. 2026, [2611.21531](https://arxiv.org/abs/2611.21531); van Greevenbroek et al. 2025, [2412.07464](https://arxiv.org/abs/2412.07464) | near-optimal alternatives over pathways | A |
| Coolen, Penney, Sherrington 1993, [NIPS](https://papers.neurips.cc/paper_files/paper/1993/file/c0f168ce8900fa56e57789e2a2f2c9d0-Paper.pdf) | two temperatures as partial annealing | A |

## Uncertain prices, regret, hedging (1 January 2027, for theory/41 §41.8, where results and differences stand)
| paper | gives | read |
|---|---|---|
| Schricker et al. 2026, [2611.21531](https://arxiv.org/abs/2611.21531) | all plans below a regret limit in every price scenario, hydrogen or gas at an industrial site | S |
| van Greevenbroek et al. 2025, [2412.07464](https://arxiv.org/abs/2412.07464) | green hydrogen in Europe over 216 scenarios with PyPSA-Eur | S |
| Pickering, Lombardi, Pfenninger 2022, [PMC9220955](https://pmc.ncbi.nlm.nih.gov/articles/PMC9220955/) | all sectors, Europe, 98 nodes, 2-hourly, one year: 441 systems within 10 % of least cost; no distribution claimed (theory/42 §42.8) | S |
| Neumann, Brown 2021, [2111.14443](https://arxiv.org/abs/2111.14443) | near-optimal ranges under uncertain capital costs; Table 1: ranges of the annuities | S |
| Grochowicz et al. 2023, [2206.12242](https://arxiv.org/abs/2206.12242) | intersection of the near-optimal sets of many weather years | A |
| Xiong, Brown, Riepin 2025, [2507.01860](https://arxiv.org/abs/2507.01860) | PyPSA-Eur with all sectors: regret table for hydrogen and CO₂ pipelines | S |
| Möbius, Riepin 2020, working paper BTU 2020(3) | regret table and value of information, European power and gas | S |
| Wiest et al. 2025, [2505.13277](https://arxiv.org/abs/2505.13277) | regret curves over 1 000 worlds, biomass in Switzerland | S |
| Ganter et al. 2024, [2407.05988](https://arxiv.org/abs/2407.05988) | hydrogen supply with least regret, demand and biomass uncertain | A |
| Riepin, Möbius, Müsgens 2020, [2008.07221](https://arxiv.org/abs/2008.07221) | power and gas in two stages: cost of ignoring uncertainty | S |
| van der Weijde, Hobbs 2011, [EPRG 1102](https://jbs.cam.ac.uk/wp-content/uploads/2023/12/eprg-wp1102.pdf) | values of information, of a stochastic plan, of waiting; British grid | S |
| Patankar et al. 2022, [PDF](https://ardequeiroz.github.io/files/paper42.pdf) | robust planning with a budget of uncertainty, USA | S |
| Möbius et al. 2021, [2110.04088](https://arxiv.org/abs/2110.04088) | risk aversion (CVaR) and flexible plants in Europe | A |

## Many weather years, near-optimal systems, resolution (1 January 2027, for theory/42)
| paper | gives | read |
|---|---|---|
| Gøtske et al. 2024, [2404.12178](https://arxiv.org/abs/2404.12178) | 62 weather years one at a time, 37 nodes, all sectors, each layout run in the other years | S |
| Grochowicz, Bloomfield, Victoria 2025, [2508.05163](https://arxiv.org/abs/2508.05163) | 80 years one at a time, 90 nodes hourly; backup and stress tests | S |
| Göke, Schmidt, Kendziorski 2024, [2208.07078](https://arxiv.org/abs/2208.07078) | several climatic years jointly by stabilised Benders | S |
| Schmidt 2025, [2505.12538](https://arxiv.org/abs/2505.12538) | 35 years jointly, single nodes, limited foresight | S |
| Kebrich et al. 2026, [2504.06750](https://arxiv.org/abs/2504.06750) | repairing one-year systems against 40 years, Germany | S |
| Bernecker et al. 2026, [2507.11361](https://arxiv.org/abs/2507.11361) | adaptive robust optimisation, regional Dunkelflaute, 50 nodes | S |
| Dubois, Ernst, [PDF](https://orbi.uliege.be/bitstream/2268/305800/1/isgt_impact_of_time_space_resolution_on_necessary_conditions_accepted.pdf) | least capacities for near-optimality at 100 to 400 nodes | S |
| Frysztacki et al. 2021, [2101.10859](https://arxiv.org/abs/2101.10859) | 37 to 1 024 nodes, one year | A |
| G-ORACLE 2026, [2610.32759](https://arxiv.org/abs/2610.32759); cutting planes for MGA 2025, [2510.26029](https://arxiv.org/abs/2510.26029) | faster exploration of near-optimal sets, one year | S |
