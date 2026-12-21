#!/bin/bash
#SBATCH --account=epi
#SBATCH --qos=epi
#SBATCH --cpus_per_task=1
#SBATCH --time=00:15:00
#SBATCH --mem-per-cpu=4gb
#SBATCH --job-name=test


module purge
module load conda

conda activate SCARCH_HIERARSIR

python ../operational/hierarchical_training.py

conda deactivate