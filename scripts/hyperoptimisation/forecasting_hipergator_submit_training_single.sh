#!/bin/bash
#SBATCH --account=epi
#SBATCH --qos=epi-b

phi=$1
omega=$2
w_sd_hyper=$3
sigma_grw=$4
run_id=$5

echo "Training with phi=${phi}, omega=${omega}, w_sd_hyper=${w_sd_hyper}, sigma_grw=${sigma_grw}"

module purge
module load conda

conda activate SCARCH_HIERARSIR

python incremental_forecast.py \
    --run_id "${run_id}" \
    --phi "${phi}" \
    --omega "${omega}" \
    --w_sd_hyper "${w_sd_hyper}" \
    --sigma_grw "${sigma_grw}" \
    --low_storage true

conda deactivate