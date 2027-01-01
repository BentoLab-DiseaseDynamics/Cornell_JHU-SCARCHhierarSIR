#!/bin/bash
#SBATCH --account=epi
#SBATCH --qos=epi-b

phi=$1
omega=$2
w_sd_hyper=$3
run_id=$4
seasons=("${@:5}")

echo "Training with phi=${phi}, omega=${omega}, w_sd_hyper=${w_sd_hyper}"

module purge
module load conda

conda activate SCARCH_HIERARSIR

python ../operational/hierarchical_training.py \
    --run_id "${run_id}" \
    --seasons "${seasons[@]}" \
    --phi "${phi}" \
    --omega "${omega}" \
    --w_sd_hyper "${w_sd_hyper}" \
    --low_storage true

conda deactivate