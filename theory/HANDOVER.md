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
1. **Work from a machine where `results/` is not locked** (§4). Test with a time limit, once: `timeout 8 ls results | wc -l`. On login01 avoid everything that touches `results/`, also a plain `git status` (give it paths); each attempt leaves one more frozen process.
2. **Get the other session going again** and tell it what it has not received (§5).
3. **Run `theory/scripts/check_needed.py`** (command in its header) and put $c(f)$ into 11 §11.5. It has never run: check it first, as described there.
4. **Compare the prediction 09 §9.3 with the measurement** ([../docs/move_ladder.md](../docs/move_ladder.md) §14, "The part across steps"), add a short section to 09, update row E50 of `docs/experiments.md`.
5. **Correct `scripts/check_pairs.py`** (stores from 24 hours, not 100), rerun it and `check_fall.py`, correct the split of the pumped stores in 09 §9.2.

Later: `b_a` in 08 and `docs/system/` once the owner has decided; Prop. 8 as a theorem; cutting responses in space (10 §10.3); the response step of 10 §10.6 against the repair pass; the proofs read by someone else.

## 4. The file system
- **The limit:** the folder group `coen` had reached its soft limit of 20 971 520 files (hard limit 31 457 280), and no new file could be created ("No space left on device") from about 18:20 to 19:12. We removed about 166 000 of ours (what, and how to restore: `docs/worklog.md`); others removed far more. At 19:42 there were 17.7 million. **The space is next:** 49.74 of 50 TB (soft limit; hard 60). Look with `/usr/lpp/mmfs/bin/mmlsquota -j coen --block-size auto p`.
- **Why `results/` stayed locked:** on each machine a few operations that were creating a file at 19:11, in the last seconds of the outage, never returned (`cxiWaitEventWait`). Each still holds the lock of its folder, and everything on the *same machine* that looks something up there waits behind it. On login01 these are two test writes, one of the theory session in `results/theory/` (19:11:34) and one of the other session in `results/` (19:11:44); on csp14c08 a `mkdir` of run 4138398_25 in `archive/H32/` (19:11:14). Why the file system never woke them is not known; that needs administrator tools.
- **It is not cluster-wide:** at 19:42 `results/` could be listed and read on csp14c08 and csp14c10, `archive/H32/` on login01 and csp14c10. So work from another login node (login02, login03: not tested) until login01 is repaired. These processes cannot be killed; it takes the administrators (restart of the file system client or of the node).
- **Do not cancel the stuck jobs.** Slurm takes a node out of service when it cannot kill a process ("Kill task failed"). csp14c06 and csp14c07 have been draining for that reason since 18:37 and 18:38, through jobs `tw-ftb` (4138570) and `tw-arch2` (4138573) of the project `julia-trait-bound`. csp14c08 will probably follow when 4138397_24 reaches its time limit at about 21:40. Other users have jobs on these nodes.
- More could be freed if needed, **only after asking:** `campaigns/H26/code` with three core dumps (about 14 GB, marked deletable in the work log), `external/pypsa-eur/.venv` (31 000 files, needed for network builds).

## 5. The other session
It builds and measures the sampler (E48, H31, H32, E51) and owns `device/`, `ladder/`, `barrier/`, `campaigns/`, `hpc/`, `docs/system/`, `docs/move_ladder.md`, `docs/campaigns.md`, `docs/barrier_test.md`. Do not edit these. Address by `ListAgents` ("Look at the state of work here."). Its process has been frozen on the file system since 19:12. Its requests are a colleague's, never the owner's approval.

**What it knows** (checked in its saved conversation):
- It received the objections to E51, the prediction, the line draw and the elimination order (now 11 §11.4) at 19:10:55, before it had any result. It had not reacted or passed them to its subagent when it froze.
- It has **not** received the state of the jobs (§6) and what was deleted (`docs/worklog.md`).

**Its result on the part across steps:** the outage had killed its commit; made up for it at the owner's request, text word for word from its saved conversation: end of `docs/move_ladder.md` §14, with `year_lp.jl` and `step_lp.jl`. In its judgement 09 §9.3 holds on who, where and how far; the mechanism is neither confirmed nor refuted. It does not know that this is committed.

**Reviving it.** Its process (517389 on login01) has been frozen on the locked `results/` since 19:12 and cannot be reached or stopped until the lock clears. The conversation is saved up to 19:12:21 and can be continued in a new process: `cd /p/projects/coen/esm && claude --resume cadbb6e7-4f5e-5a79-b040-db61af26971f`. Do not let both run on it: end the old process as soon as it reacts again. Its subagent for E51 had read the plan and the theory; only `barrier/src/order.jl` exists.

**Its uncommitted file** (do not touch or commit): `barrier/src/order.jl`.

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
