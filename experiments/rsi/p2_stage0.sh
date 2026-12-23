#!/bin/zsh
# Stage 0: ideal learners for both task lengths, then a convergence check with three times the particles.
cd "${0:A:h}"; R=../../results/rsi/p2; I=(.venv/bin/python p2_ideal.py)
$I $R/ideal_v2_2.pt 200 300 5 2 within:plane within:ellipsoid within:two-lines linked:ellipse
$I $R/ideal_v2_3.pt 200 300 5 3 within:plane within:ellipsoid within:two-lines linked:ellipse
$I $R/ideal_converge.pt 100 900 5 3 within:two-lines within:ellipsoid linked:ellipse
