#!/bin/bash
#SBATCH --account=epi
#SBATCH --qos=epi-b

omega=$1
w_sd_hyper=$2
run_id=$3

echo "Training with omega=${omega}, w_sd_hyper=${w_sd_hyper}"

module purge
module load conda

conda activate SCARCH_HIERARSIR

python incremental_forecast.py \
    --run_id "${run_id}" \
    --omega "${omega}" \
    --w_sd_hyper "${w_sd_hyper}" \
    --low_storage true

conda deactivate