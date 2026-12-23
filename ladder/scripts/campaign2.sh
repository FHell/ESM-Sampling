#!/bin/bash
# Parts A (random pairs in time), B (R3r, real nodes) and C (R5, meshed grid) of the ladder, local runs.
# From the repository root:   module load julia/1.12.2; bash ladder/scripts/campaign2.sh [PART=all] [NPROC=14]
# PART = A | B | C | all. NPROC single-thread niced processes (keep <= 16 threads in all).
# B needs results/ladder/nodes (scripts/extract_nodes.jl, from a 40-node snapshot); C makes results/ladder/caps.
PART=${1:-all}
NPROC=${2:-14}
OUT=results/ladder
L=$OUT/lists2
mkdir -p $L
run() { # list name, wall seconds
  for ((i=0; i<NPROC; i++)); do
    awk -v n=$NPROC -v i=$i '(NR-1)%n==i' $L/$1 > $L/$1.$i
    nice -n 19 julia --project=. -t 1 ladder/scripts/run_ladder.jl --list $L/$1.$i --wall $2 --sweeps 40000 --out $OUT < /dev/null > $L/$1.$i.log 2>&1 &
  done
  wait
  echo "$1: $(cat $L/$1.*.log | grep -c '^done') done, $(cat $L/$1.*.log | grep -c '^FAILED') failed"
}
partA() {
  : > $L/A; : > $L/Abig; : > $L/Aclose
  for n in 16 64 256 1024; do
    for v in R2:slack R2:cold R3:binding R3:cold; do echo "mix:$v:$n:rtime"; echo "mix:$v:$n:rtimed"; done >> $L/A
    for v in R2:slack R3:binding; do echo "mix:$v:$n:rtime32"; echo "cool:$v:$n:rtime"; done >> $L/A
  done
  for v in R2:slack R2:cold R3:binding R3:cold; do echo "mix:$v:4096:rtime"; echo "mix:$v:4096:rtimed"; done >> $L/Abig
  for v in R2:slack R3:binding; do echo "mix:$v:4096:rtime32"; done >> $L/Abig
  printf 'mix:R3:cold:1024:rtime\nmix:R3:cold:1024:rtimed\n' > $L/Aclose
  run A 60; run Abig 240; run Aclose 420
}
partB() {
  : > $L/B
  for q in q104 q102 q110 q114 q105; do
    for a in smoother smoother+rtime smoother+rtime32 smoother+rgas smoother+rgas32 smoother+rslong smoother+rslong32 tilt traj16 traj64 traj16+tilt; do
      echo "mix:R3r:$q:365:$a" >> $L/B
    done
  done
  for q in q104 q102; do
    for a in smoother+rtime smoother+rtime32 smoother+rgas smoother+rslong smoother+rslong32 tilt traj16 traj64 traj16+tilt; do
      echo "mix:R3r:$q:1460:$a" >> $L/B
    done
  done
  for a in smoother+rtime smoother+rtime32 smoother+rgas tilt traj64 traj16+tilt; do echo "mix:R3r:q104:8760:$a" >> $L/B; done
  echo "mix:R3r:q104:1460:smoother+rgas32" >> $L/B
  run B 150
}
partC() {
  nice -n 19 julia --project=. -t 1 ladder/scripts/grid_caps.jl < /dev/null
  : > $L/C; : > $L/Cbig
  for v in slack b05 b20; do
    for n in 16 64 256 1024 4096; do
      arms="smoother smoother+gcell smoother+gadd"; [ $v != slack ] && arms="$arms smoother+gprice"
      [ $n -ge 64 ] && [ $n -le 1024 ] && arms="$arms smoother+gcellg"
      for a in $arms; do if [ $n -ge 1024 ]; then echo "mix:R5:$v:$n:$a" >> $L/Cbig; else echo "mix:R5:$v:$n:$a" >> $L/C; fi; done
    done
    for n in 16 64 256; do
      echo "cool:R5:$v:$n:smoother"; echo "cool:R5:$v:$n:smoother+gcell"; [ $v != slack ] && echo "cool:R5:$v:$n:smoother+gprice"
    done >> $L/C
  done
  run C 60; run Cbig 220
}
case $PART in
  A) partA ;;
  B) partB ;;
  C) partC ;;
  all) partA; partB; partC ;;
esac
