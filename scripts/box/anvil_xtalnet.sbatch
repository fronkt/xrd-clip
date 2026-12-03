#!/bin/bash
#SBATCH -A che260157-gpu
#SBATCH -p gpu-debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=64 --gres=gpu:2
#SBATCH -t 00:30:00
#SBATCH -J xc-xtal
#SBATCH -o /anvil/scratch/x-fcai3/xrdclip_ops/xtalnet/logs/%x_%A_%a.out
# J1b (preregistration/2026-12-01_J1-open-model-and-external-baseline.md): XtalNet hMOF-400 structure embeddings of the
# CSD library (cache/sticks + cache/sticks_extra) and the open COD replica (cod/sticks), on Anvil gpu-debug.
# gpu-debug caps a job at 30 min and 2 GPUs, so the run is a series of slices; scripts/56 skips finished shards and
# finished 2,048-entry part files (written atomically), so a killed slice loses at most one part per GPU.
# Each GPU runs its own list of (library, shard) jobs; every shard's first part is re-embedded on CPU (parity, 1e-4).
# Submit as ONE array so the slices age together:  sbatch --array=1-2%1 anvil_xtalnet.sbatch
# Queries and eval run on the local machine (CPU) from the pulled embeddings.
set -u
S=/anvil/scratch/x-fcai3/xrdclip_ops
W=$S/xtalnet
export PATH=/anvil/projects/x-che260157/pxrd_env/bin:$PATH
export PYTHONPATH=$W/src
cd "$W"
CK=ckpt/hmof_400_cpcp.ckpt
CSD=cache/sticks,cache/sticks_extra
echo "bundle $(cat BUNDLE_COMMIT)  task ${SLURM_ARRAY_TASK_ID:-0}  host $(hostname)  start $(date -u +%FT%TZ)"
[ -f DONE ] && { echo "already done"; exit 0; }
python -c "import torch; assert torch.cuda.device_count() == 2; print(torch.__version__, torch.cuda.get_device_name(0))" || exit 2
END=$(( $(date +%s) + 25 * 60 ))

worker() {            # worker <gpu> <dirs:emb_dir:shard> ...
    local gpu=$1; shift
    local job dirs emb sh left rc
    for job in "$@"; do
        IFS=: read -r dirs emb sh <<< "$job"
        left=$(( END - $(date +%s) ))
        [ $left -lt 90 ] && return 0
        CUDA_VISIBLE_DEVICES=$gpu XRD_STICK_DIRS=$dirs timeout --signal=TERM $left \
            python scripts/56_xtalnet_embed.py lib --ckpt $CK --emb_dir $emb --device cuda --edges 1048576 \
            --threads 16 --shard $sh > logs/gpu${gpu}_${SLURM_JOB_ID}.log.part 2>&1
        rc=$?
        cat logs/gpu${gpu}_${SLURM_JOB_ID}.log.part >> logs/gpu${gpu}.log
        [ $rc -eq 124 ] && return 0
        [ $rc -ne 0 ] && { echo "gpu$gpu FAIL rc=$rc on $job" >> logs/gpu${gpu}.log; return $rc; }
    done
    return 0
}

worker 0 "$CSD:cache/xtalnet_hmof400:0" "$CSD:cache/xtalnet_hmof400:1" "$CSD:cache/xtalnet_hmof400:2" \
         "cod/sticks:cache/xtalnet_hmof400_cod:0" "cod/sticks:cache/xtalnet_hmof400_cod:1" \
         "cod/sticks:cache/xtalnet_hmof400_cod:2" &
P0=$!
sleep 20              # the first worker writes each emb_dir's manifest.json
worker 1 "$CSD:cache/xtalnet_hmof400:3" "$CSD:cache/xtalnet_hmof400:4" "$CSD:cache/xtalnet_hmof400:5" \
         "$CSD:cache/xtalnet_hmof400:6" "cod/sticks:cache/xtalnet_hmof400_cod:3" \
         "cod/sticks:cache/xtalnet_hmof400_cod:4" "cod/sticks:cache/xtalnet_hmof400_cod:5" &
P1=$!
wait $P0; r0=$?
wait $P1; r1=$?
tail -n 3 logs/gpu0.log logs/gpu1.log
n=$(ls cache/xtalnet_hmof400/emb_*.npy cache/xtalnet_hmof400_cod/emb_*.npy 2>/dev/null | wc -l)
echo "workers rc=$r0/$r1  shard embeddings $n/13  $(date -u +%FT%TZ)"
[ $r0 -eq 0 ] && [ $r1 -eq 0 ] && [ "$n" -eq 13 ] && touch DONE
[ $r0 -eq 0 ] && [ $r1 -eq 0 ] && exit 0
exit 1
