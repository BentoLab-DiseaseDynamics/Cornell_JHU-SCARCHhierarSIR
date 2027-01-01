#!/bin/bash

run_id="exclude_None"
seasons=("2023-2024" "2024-2025" "2025-2026")

cores=4
time="32:00:00"

phis=(0.3 0.35 0.4 0.45 0.5)
omegas=(0.02 0.025 0.03 0.035 0.04)
w_sd_hypers=(0.0025 0.005 0.0075 0.01 0.0125)

for phi in "${phis[@]}"; do
    for omega in "${omegas[@]}"; do
        for w_sd_hyper in "${w_sd_hypers[@]}"; do

            echo "Submitting job for run ID '${run_id}': phi=${phi}, omega=${omega}, w_sd_hyper=${w_sd_hyper}"

            job_id=$(sbatch --parsable \
                --cpus-per-task "$cores" \
                --time="$time" \
                --job-name="${run_id}-phi_${phi}-omega_${omega}-wsd_${w_sd_hyper}" \
                --mem-per-cpu=4gb \
                training_hipergator_submit_training_single.sh \
                "$phi" \
                "$omega" \
                "$w_sd_hyper" \
                "$run_id" \
                "${seasons[@]}")

            sleep 0.1

        done
    done
done