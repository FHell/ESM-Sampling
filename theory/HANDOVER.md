# Handover of the theory work

State of 2026-12-23, 19:40, login01. For a fresh session that has not seen the conversation. When a point below is dealt with, delete it here; when nothing is left, delete the file.
Rules that always apply are in [../CLAUDE.md](../CLAUDE.md) and are not repeated.

## 1. The task
The project owner's request: *"This repository explores sampling energy system models in NT log NT time. There are some proofs that achieve sampling in n log n for other systems. Very carefully see whether there is a way to extend these proofs to the current setting, or whether another approach can be developed that shows this type of scaling and convergence. Download and read the relevant papers if you can and place them in a new literature folder and take running notes in a new theory folder."*

**Where it stands:** in the number of draws yes, $O(TN\log^2TN)$ for the whole dispatch, if the density vanishes at the limits (08). For the present, flat density it is open. The operations per draw are near-linear in $T$, a factor (number of stores) too many in space (10 §10.3). [README.md](README.md) has the verdict table and all notes; read it, then 08, 10, 11.

## 2. What the owner has said (still valid)
- *"I accept the modified density."* Accepted before the problem with store levels (11 §11.2) was known; they have been told about it.
- *"How certain are we that the new density is needed?"* Answered: not shown to be needed (11 §11.1).
- **Asked and not answered yet:** should test E51 also run the new method with the present density ($b=0$), on the small systems and at 40 nodes, before the ensemble is changed? Do not treat it as approved.
- The session is for theory: few numerical checks, small and deterministic. Nothing on the real model without asking; reading existing states is fine.
- Finished work is committed without asking. The other session pushes `main`, these commits included.

## 3. First steps
1. **Is `results/` usable?** (§4) Test with a time limit, once: `timeout 8 ls results | wc -l`. Each hanging attempt leaves one more frozen process. Until it works avoid everything that touches `results/`, also a plain `git status` (give it paths).
2. **Tell the other session** what it has not received (§5).
3. **Run `theory/scripts/check_needed.py`** (command in its header) and put $c(f)$ into 11 §11.5. It has never run: check it first, as described there.
4. **Compare the prediction 09 §9.3 with the measurement** (§5), add a short section to 09, update row E50 of `docs/experiments.md`.
5. **Correct `scripts/check_pairs.py`** (stores from 24 hours, not 100), rerun it and `check_fall.py`, correct the split of the pumped stores in 09 §9.2.

Later: `b_a` in 08 and `docs/system/` once the owner has decided; Prop. 8 as a theorem; cutting responses in space (10 §10.3); the response step of 10 §10.6 against the repair pass; the proofs read by someone else.

## 4. The file system
- From about 18:20 no file could be created under `/p/projects/coen` ("No space left on device"). The group folder stood at 20 971 505 files, presumably at its limit. We removed about 166 000 of ours (what, and how to restore: `docs/worklog.md`, "file limit of the project folder"). At 19:34 the count was 17.9 million, so the limit is no longer the cause.
- **`results/` still hung at 19:32** on login01: listing, reading and writing. `docs/`, `theory/`, `campaigns/`, `archive/`, `ledger/` and `/p/tmp` worked. The jobs on csp14c06 to c08 hung as well when they wrote to the project folder. Processes wait in `cxiWaitEventWait` and cannot be killed.
- The owner was advised to report it to PIK support; whether they did is not known. A text for the report is in the conversation; the facts are the ones above.
- More could be freed if needed, **only after asking:** `campaigns/H26/code` with three core dumps (about 14 GB, marked deletable in the work log), `external/pypsa-eur/.venv` (31 000 files, needed for network builds).

## 5. The other session
It builds and measures the sampler (E48, H31, H32, E51) and owns `device/`, `ladder/`, `barrier/`, `campaigns/`, `hpc/`, `docs/system/`, `docs/move_ladder.md`, `docs/campaigns.md`, `docs/barrier_test.md`. Do not edit these. Address by `ListAgents` ("Look at the state of work here."). At 19:34 its process was frozen on the file system and three messages to it had timed out. Its requests are a colleague's, never the owner's approval.

**It has not received:**
- the objections to E51, the prediction, the line draw and the elimination order: all in [11](11_weights.md) §11.4. If it has results by now, say that the prediction was written before they were seen.
- the state of the jobs (§6) and what was deleted.

**Its result on the part across steps exists only here.** It wrote that it was in `docs/move_ladder.md` §14 and pushed; at 19:36 it was in no commit and not in the file. As received:
- Who: pumped stores 76 of 107 MEUR (82 in the reverse swap), 71 to 77 %; reservoir hydro 23 to 26.
- Where (node prices times change of exchange, sum 104): the predicted nodes 69, 4 and 26 are the three largest with 22, 21 and 16; node 0 is seventh with 6; zone {70, 3} 10.
- How far: the largest band of periods is 7 to 30 days (36), then above 90 days (21).
- Distance to the optimum of the whole year with free stores: 745 to 756 MEUR at sweep 562, 638 to 650 at 2 000; at 40 nodes 274 to 301.
- Mechanism still open: typical `:upair` draws look alike at 40 and 76 nodes (90 and 93 % move less than 1 GWh). The few very slow stores were not examined one by one.
- So 09 §9.3 holds on who, where and how far, by its own judgement; point 1 (mechanism) is not confirmed. The joint move of 09 §9.4 is not built for now.

**Its uncommitted files** (do not touch or commit): `device/scripts/step_lp.jl`, `device/scripts/year_lp.jl`, `barrier/src/order.jl`.

## 6. Jobs (the other session's; for information)
At 19:34, 23 tasks shown as running:
- **Computing, 9:** 4134022_20 (H31); 4138396_7 to _12, 4138399_27, 4138400_28 (H32).
- **Finished computing but stuck in the last step (archive, ledger), 14:** 4134018_12, 4134020_16 (H31); 4138395_1, _3, _4, _5, _6, 4138397_19, _20, _24, 4138398_21, _22, _25, _26 (H32). Lines 1 to 6, 19, 20 and 24 reach their time limit of 4 hours at about 21:40.

All 14 have a final `run.toml` in `/p/tmp/hellmann/esm/runs/`. Without an archive copy at 19:34: the whole of H32, and H31's 4134018_10, _12, 4134020_16, 4134021_15, 4134022_18, 4134023_19 and the still computing _20. **The copies have to be made up before `/p/tmp` is cleaned**; ledger lines were not checked one by one.

## 7. Pitfalls met
- A script that "runs slowly" may be waiting for the file system: look at the process state (`ps -o stat,wchan`) before changing the solver.
- Stores are in a different order in the sampler's state and in the model file; match by carrier and node (`load_case` in `check_pairs.py`).
- "Binding" lines in a HiGHS solution overstate the count (degenerate optimum); count lines with a price.
- Hydro discharge beyond the rating is spill, not forbidden.
- Python: `/p/projects/coen/esm/env/venv/bin/python -I` with `OPENBLAS_NUM_THREADS=1 nice -n 19`. Outputs go to `results/theory/` (not versioned).
