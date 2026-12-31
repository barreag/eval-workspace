#!/bin/bash
set -eu
export PYTHONPATH="../retrieval-lab:../eval-skill/scripts:${PYTHONPATH:-}"
case "$1" in
    dev|selection|test) ;;
    *) exit 2 ;;
esac
mkdir -p results
python3 -m unittest
python3 prepare.py "$1"
python3 experiment.py "$1"
