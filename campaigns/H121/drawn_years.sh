#!/bin/bash
# the years of power_drawn_62.h5: draw 1 of every year, then draw 2, then 3 to 8 of the three years whose gas income hangs on it, so that every prefix is usable
{ for d in 1 2; do for y in $(seq 2001 2022); do echo ${y}0$d; done; done; for d in $(seq 3 8); do for y in 2003 2010 2022; do echo ${y}0$d; done; done; } | paste -sd,
