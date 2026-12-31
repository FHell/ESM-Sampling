#!/bin/bash
# H112, second count: the seven side checks of a start (six counted, the second one after a step with rounds) spread over its 1 500 steps of some 98 s: one job a check, begun HOURS apart (6: 220 steps), the first one an hour after now. Each makes the check that is missing up to K, so a lost one is made by the next; a preempted one: the same line of sbatch.
#   bash campaigns/H112/side_spread.sh <1 or 2> [HOURS=6]        from the root of the pinned code of the count, once the count of the start runs
i=${1:?}; h=${2:-6}; for k in 1 2 3 4 5 6 7; do sbatch --parsable --array=$i --begin=now+$((60 + (k - 1) * h * 60))minutes --time=8:00:00 --export=ALL,K=$k,LONG=20,AGES="4 0 15 9 18 2 17" campaigns/H112/side.sbatch; done
