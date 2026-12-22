#!/bin/bash
# The whole local campaign (R0-R4 mixing and cooling): NPROC processes x 4 threads, niced.
# Run from the repository root:  bash ladder/scripts/campaign.sh [NPROC=4]
# Needs julia 1.12 (module load julia/1.12.2).
NPROC=${1:-4}
OUT=results/ladder
mkdir -p $OUT/lists
L=$OUT/lists
: > $L/mix; : > $L/mixbig; : > $L/cool
add() { if [ $2 -ge 4096 ]; then echo "mix:$1:$2:$3" >> $L/mixbig; else echo "mix:$1:$2:$3" >> $L/mix; fi; }
for n in 16 64 256 1024 4096; do
  for a in smoother addwin tilt; do
    add R0:box $n $a; add R0:free $n $a; add R2:slack $n $a; add R3:binding $n $a
  done
  for a in smoother rpair addwin tilt; do add R1:b10 $n $a; add R1:b300 $n $a; done
  for a in traj16 traj32 traj16+tilt; do add R3:binding $n $a; done
  for a in smoother addwin tilt nested; do add R4:slack $n $a; add R4:binding $n $a; add R4:comb $n $a; done
done
for n in 16 64 256 1024; do
  for a in smoother addwin tilt; do add R2:cold $n $a; add R3:cold $n $a; done
  for a in traj16 traj16+tilt; do add R3:cold $n $a; done
done
# longer chains where the window of a tilt arm does not close in the short runs
: > $L/long1024; : > $L/long4096
for a in R2:slack:%:tilt R3:binding:%:tilt R3:binding:%:traj16+tilt R1:b300:%:tilt R2:cold:%:tilt R3:cold:%:tilt R3:cold:%:traj16+tilt; do
  echo "mix:${a/\%/1024}" >> $L/long1024
  case $a in R2:cold*|R3:cold*) ;; *) echo "mix:${a/\%/4096}" >> $L/long4096 ;; esac
done
# third round: the windows still open after the long runs (cold twin at 256 and 1024, nested at 4096)
printf 'mix:%s\n' R2:cold:1024:tilt R3:cold:1024:tilt R3:cold:1024:traj16+tilt > $L/close900
printf 'mix:%s\n' R2:cold:256:tilt R3:cold:256:tilt R3:cold:256:traj16+tilt R4:comb:4096:nested R4:slack:4096:nested > $L/close400
for n in 16 64 256 1024; do
  for a in smoother addwin tilt; do echo "cool:R1:b10:$n:$a" >> $L/cool; echo "cool:R2:slack:$n:$a" >> $L/cool; done
  for a in smoother tilt traj16+tilt; do echo "cool:R3:binding:$n:$a" >> $L/cool; done
  for a in smoother tilt nested; do echo "cool:R4:slack:$n:$a" >> $L/cool; echo "cool:R4:comb:$n:$a" >> $L/cool; done
done
run() { # list, wall, sweeps
  for ((i=0; i<NPROC; i++)); do
    awk -v n=$NPROC -v i=$i '(NR-1)%n==i' $L/$1 > $L/$1.$i
    nice -n 19 julia --project=. -t 4 ladder/scripts/run_ladder.jl --list $L/$1.$i --wall $2 --sweeps $3 --out $OUT > $L/$1.$i.log 2>&1 &
  done
  wait
  echo "$1 finished: $(cat $L/$1.*.log | grep -c '^done') done, $(cat $L/$1.*.log | grep -c '^FAILED') failed"
}
closeruns() { # 3 + 5 threads, side by side
  nice -n 19 julia --project=. -t 3 ladder/scripts/run_ladder.jl --list $L/close900 --wall 900 --out $OUT > $L/close900.log 2>&1 &
  nice -n 19 julia --project=. -t 5 ladder/scripts/run_ladder.jl --list $L/close400 --wall 400 --out $OUT > $L/close400.log 2>&1 &
  wait
  grep -h "^done\|^FAILED\|^INVALID" $L/close900.log $L/close400.log
}
case ${PART:-all} in
  mix) run mix 45 40000 ;;
  mixbig) run mixbig 150 40000 ;;
  long) run long1024 300 40000; run long4096 700 40000 ;;
  close) closeruns ;;
  cool) run cool 60 0 ;;
  all) run mix 45 40000; run mixbig 150 40000; run long1024 300 40000; run long4096 700 40000; closeruns; run cool 60 0 ;;
esac
