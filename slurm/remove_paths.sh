#!/bin/bash -l
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=8g
#SBATCH -J "remove_paths"
#SBATCH -p short
#SBATCH -t 04:00:00
#SBATCH --output=%x_%j.log
set -e
for path in $PATHS; do
    echo "removing $path"
    rm -rf -- "$path"
done
echo "done"
