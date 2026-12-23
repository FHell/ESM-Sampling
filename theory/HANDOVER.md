# Handover of the theory work

State of 2026-12-23, 20:05, login01. For a fresh session that has not seen the conversation. When a point below is dealt with, delete it here; when nothing is left, delete the file.
Rules that always apply are in [../CLAUDE.md](../CLAUDE.md) and are not repeated.

## 1. The task
The project owner's request: *"This repository explores sampling energy system models in NT log NT time. There are some proofs that achieve sampling in n log n for other systems. Very carefully see whether there is a way to extend these proofs to the current setting, or whether another approach can be developed that shows this type of scaling and convergence. Download and read the relevant papers if you can and place them in a new literature folder and take running notes in a new theory folder."*

**Where it stands:** in the number of draws yes, $O(TN\log^2TN)$ for the whole dispatch, if the density vanishes at the limits (08). For the present, flat density it is open. The operations per draw are near-linear in $T$, a factor (number of stores) too many in space (10 §10.3). [README.md](README.md) has the verdict table and all notes; read it, then 08, 10, 11.

## 2. What the owner has said (still valid)
- *"I accept the modified density."* Accepted before the problem with store levels (11 §11.2) was known; they have been told about it.
- *"How certain are we that the new density is needed?"* Answered: not shown to be needed; at 40 nodes the present one looks harmless except for the mean hydro level (11 §11.1, §11.5).
- **Asked and not answered yet:** should test E51 also run the new method with the present density ($b=0$), on the small systems and at 40 nodes, before the ensemble is changed? Do not treat it as approved.
- The session is for theory: few numerical checks, small and deterministic. Nothing on the real model without asking; reading existing states is fine.
- Finished work is committed without asking. The other session pushes `main`, these commits included.

## 3. Next steps
1. **When E51 reports:** compare with the prediction 11 §11.4 as it was written; do not edit the prediction.
2. The mechanism behind the slow pumped stores (09 §9.3, Outcome): look at the few slowest stores one by one, on existing states (`scripts/check_pairs.py 76|76late`).
3. $c(f)$ at a larger network once a run there has arrived (11 §11.5). At 76 and 256 nodes H31's cost still falls (`docs/move_ladder.md` §15).
4. `b_a` in 08 and `docs/system/` once the owner has decided.
5. Prop. 8 as a theorem; cutting responses in space (10 §10.3); the response step of 10 §10.6 against the repair pass; the proofs read by someone else.

## 4. The file system
- The outage of 2026-12-23 (18:20 to 19:57) is over; what happened is in `docs/worklog.md`, "file limit of the project folder". If "No space left on device" returns: `/usr/lpp/mmfs/bin/mmlsquota -j coen --block-size auto p` shows files and space against the limits. **The space stood at 49.74 of 50 TB** (soft limit; hard 60).
- If a folder hangs, do not test it repeatedly: each attempt can leave a process that cannot be killed. On a compute node that takes the node out of service ("Kill task failed"), as happened to csp14c06 and csp14c07.
- More could be freed if needed, **only after asking:** `campaigns/H26/code` with three core dumps (about 14 GB, marked deletable in the work log), `external/pypsa-eur/.venv` (31 000 files, needed for network builds).

## 5. The other session
It builds and measures the sampler (E48, H31, H32, E51) and owns `device/`, `ladder/`, `barrier/`, `campaigns/`, `hpc/`, `docs/system/`, `docs/move_ladder.md`, `docs/campaigns.md`, `docs/barrier_test.md`. Do not edit these. Address by `ListAgents` ("Look at the state of work here."). It is running again (20:00) and asks that its conversation is **not** resumed in a second process. Its requests are a colleague's, never the owner's approval.
- It has adopted one weight per limit for E51 and prepared $b=0$ in the code; whether that arm is measured is the owner's decision, asked by both sessions.

## 7. Pitfalls met
- A script that "runs slowly" may be waiting for the file system: look at the process state (`ps -o stat,wchan`) before changing the solver.
- Stores are in a different order in the sampler's state and in the model file; match by carrier and node (`load_case` in `check_pairs.py`).
- "Binding" lines in a HiGHS solution overstate the count (degenerate optimum); count lines with a price.
- Hydro discharge beyond the rating is spill, not forbidden.
- Python: `/p/projects/coen/esm/env/venv/bin/python -I` with `OPENBLAS_NUM_THREADS=1 nice -n 19`. Outputs go to `results/theory/` (not versioned).
