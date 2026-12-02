#!/bin/bash
#SBATCH -A che260157-gpu
#SBATCH -p gpu-debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=32 --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -J xc-cod
#SBATCH -o /anvil/scratch/x-fcai3/xrdclip_ops/codtrain/logs/%x_%A_%a.out
# J1a (preregistration/2026-12-01_J1-open-model-and-external-baseline.md): COD-only model, d3_sym_s0 recipe.
# gpu-debug caps a job at 30 min and the plain gpu queue starts in ~2 months, so the run is an array of 30-min slices
# that resume from state.pt (written atomically every epoch). Submit once, as ONE array so every slice ages together:
#   sbatch --array=1-6%1 anvil_cod_train.sbatch
# Everything lives on user scratch (the project fileset refuses new files).
set -u
S=/anvil/scratch/x-fcai3/xrdclip_ops
W=$S/codtrain
export PATH=/anvil/projects/x-che260157/pxrd_env/bin:$PATH
export PYTHONPATH=$W/src
cd "$W"
RUN=runs/cod_sym_s0
echo "bundle $(cat BUNDLE_COMMIT)  task ${SLURM_ARRAY_TASK_ID:-0}  host $(hostname)  start $(date -u +%FT%TZ)"
[ -f $RUN/DONE ] && { echo "already done"; exit 0; }
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 2
# stop python before Slurm's kill so no epoch is cut mid-save (state.pt is also written via os.replace)
timeout --signal=TERM 26m python -m xrdclip.train --sticks $S/cod/sticks --train_refs refcodes/cod/cod_train.txt \
    --val_refs refcodes/cod/cod_val.txt --poly_families refcodes/cod/cod_families.json --out $RUN --epochs 60 \
    --batch_size 512 --workers 28 --realism --symops --val_mode degraded --seed 0 --resume
rc=$?
echo "train rc=$rc $(date -u +%FT%TZ)"
[ $rc -eq 0 ] && [ -f $RUN/last.pt ] && touch $RUN/DONE
[ $rc -eq 124 ] && exit 0      # timed out on purpose; the next slice resumes
exit $rc
