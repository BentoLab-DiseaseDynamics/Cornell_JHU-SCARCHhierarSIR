#!/bin/bash

run_id="exclude_None"

cores=4
time="4:00:00"

phis=(0.3 0.35 0.4 0.45 0.5)
omegas=(0.02 0.025 0.03 0.035 0.04)
w_sd_hypers=(0.0025 0.005 0.0075 0.01 0.0125)
sigma_grws=(0.10 0.125 0.15 0.175 0.20 0.225 0.25 0.275 0.30)

for phi in "${phis[@]}"; do
    for omega in "${omegas[@]}"; do
        for w_sd_hyper in "${w_sd_hypers[@]}"; do
            for sigma_grw in "${sigma_grws[@]}"; do

                echo "Submitting job for run ID '${run_id}': phi=${phi}, omega=${omega}, w_sd_hyper=${w_sd_hyper}, sigma_grw=${sigma_grw}"

                job_id=$(sbatch --parsable \
                    --cpus-per-task "$cores" \
                    --time="$time" \
                    --job-name="${run_id}-phi_${phi}-omega_${omega}-wsd_${w_sd_hyper}-sigma_grw_${sigma_grw}" \
                    --mem-per-cpu=2gb \
                    forecasting_hipergator_submit_training_single.sh \
                    "$phi" \
                    "$omega" \
                    "$w_sd_hyper" \
                    "$sigma_grw" \
                    "$run_id")

                sleep 0.1

            done
        done
    done
done