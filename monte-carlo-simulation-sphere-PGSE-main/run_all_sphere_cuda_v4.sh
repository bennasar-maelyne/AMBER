#!/bin/bash

# Necrosis (two-population alive/dead) LUT — GPU batch runner.
# Same loop structure as run_all_sphere_cuda.sh, pointed at the necrosis
# executable instead of main_PGSE_bvec_cuda.
#
# IMPORTANT: this executable must be compiled from
# lib/rms/main_PGSE_bvec_necrosis.cu (Maelyne, Aug 2025), NOT reused from
# main_PGSE_bvec_cuda. The two-population physics (kappa_alive, kappa_dead,
# f_alive, swelling_factor) only exist in the necrosis source — the old
# binary would run and produce output, but silently as a single-population
# simulation ignoring those 4 parameters (wrong physics, not a crash).
# Compile the same way main_PGSE_bvec_cuda was built from main_PGSE_bvec.cu
# (same nvcc flags/toolchain), just from main_PGSE_bvec_necrosis.cu.

# === Configuration ===
CUDA_EXECUTABLE_PATH="/path/to/main_PGSE_bvec_necrosis_cuda"
LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

# === Loop on every directory sphere_#### ===
total=$(ls -d sphere_???? 2>/dev/null | wc -l)
count=0

for dir in sphere_????; do
    count=$((count+1))
    echo "--------------------------------------------"
    echo " Treating directory : $dir ($count/$total)"

    if [ -d "$dir" ]; then
        cp "$CUDA_EXECUTABLE_PATH" "$dir"
        cd "$dir"

        echo "Running simulation in $dir"
        ./main_PGSE_bvec_necrosis_cuda > "../$LOG_DIR/${dir}.log" 2>&1

        echo "Simulation finished for $dir"
        cd ..
    else
        echo " Directory $dir not found, skipping the task."
    fi
done

echo " All simulations terminated ($total spheres) !"
