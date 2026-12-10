#!/bin/bash
# One entry point for everything on the Hydra cluster (shared). Run from the repo on hydra:
#
#   bash cluster/hydra.sh setup [--tabpfn]  # once: build the container (CPU job, ~15 min);
#                                        # --tabpfn: TabPFN container for the ms2 baselines
#   bash cluster/hydra.sh test [--tabpfn] [--long] [ARGS]  # pytest on a CPU node (15 min; --long: 2 h)
#   bash cluster/hydra.sh data           # case studies -> /home/space/datasets/dopfn_case_studies
#   bash cluster/hydra.sh artifacts      # the authors' Do-PFN weights -> Do-PFN/artifacts (no job)
#   bash cluster/hydra.sh smoke          # 10-minute training test on a GPU
#   bash cluster/hydra.sh train [--long|--partition P] [--name NAME] [--cpus N] [--seed N] [--max-minutes M] [config]
#                                        # (2 h job; --long: 5 h; P: 2h/5h/2d/7d); again = continue; --name = separate
#                                        # run in outputs/train/NAME; --cpus = CPU cores (default 8);
#                                        # --seed = override the config seed (data and init)
#                                        # --max-minutes = stop earlier than the partition limit (timing tests)
#   bash cluster/hydra.sh train-pack [--partition P] [--cpus-per-run N] --label L NAME:SEED:CONFIG...
#                                        # several runs in one job, one GPU each (only jobs are limited)
#   bash cluster/hydra.sh evaluate [--name NAME]  # trained model vs. baselines -> outputs/eval/NAME
#   bash cluster/hydra.sh evaluate-ms2 [--partition P|--cpu] [--config F] [METHOD...]  # ms2 -> outputs/eval/ms2
#   bash cluster/hydra.sh status         # your jobs and the end of the newest log
#
# Every step submits a SLURM job and returns immediately; `status` shows how it is going.
# Run it in a normal login session (ssh <username>@hydra.ml.tu-berlin.de).
# Optional: export DOPFN_MAIL=<email> to get an email when a job ends or fails.
# Optional: DOPFN_AFTER=<jobid>[:<jobid>] bash cluster/hydra.sh ... starts the job after those jobs.
# Optional: DOPFN_CONSTRAINT=80gb requests a node feature (the 7.35M model needs more than a 24 GB 3090).
# See cluster/README.md for the step-by-step guide.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
SIF=${DOPFN_SIF:-$HOME/containers/dopfn.sif}
# ms2: TabPFN (v2) needs scikit-learn < 1.7, so the S-/T-learner run in their own container (D11).
TABPFN_SIF=${DOPFN_TABPFN_SIF:-$HOME/containers/dopfn-tabpfn.sif}
export DOPFN_CASE_STUDY_ROOT=${DOPFN_CASE_STUDY_ROOT:-/home/space/datasets/dopfn_case_studies}
export PYTHONPATH="$PWD/src:$PWD/Do-PFN-prior"
DO_PFN_URL=https://github.com/jr2021/Do-PFN
DO_PFN_COMMIT=90d67433b43c4d52d752dc336070f525ff856e0b  # same as our copy, docs/third-party.md
# Course accounts (pml) may not use gpu-2h, gpu-5h, ...; they have their own gpu-teaching-* partitions.
# A job in a partition that denies the account stays pending forever with reason PartitionConfig.
GPU=${DOPFN_GPU_PARTITIONS:-gpu-teaching}
# Each of these partitions has its own limit of running jobs per user (2h: 2, 5h: 2, 2d: 1, 7d: 1),
# so spreading runs over them runs more at once. Sets $partition and $minutes (stop 15 min early).
use_partition() {
    case "$1" in
    2h) partition=$GPU-2h minutes=105 ;;
    5h) partition=$GPU-5h minutes=285 ;;
    2d) partition=$GPU-2d minutes=2865 ;;
    7d) partition=$GPU-7d minutes=10065 ;;
    *) echo "--partition needs 2h, 5h, 2d or 7d" >&2; exit 1 ;;
    esac
}
mkdir -p logs

for tool in sbatch squeue; do
    command -v "$tool" >/dev/null || {
        echo "SLURM command '$tool' not found. Run this on hydra in a login shell (bash -l)." >&2
        exit 1
    }
done

usage() {
    sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
}

need_container() {
    if [[ ! -f "$SIF" ]]; then
        echo "No container at $SIF yet. Run 'bash cluster/hydra.sh setup' first and wait for the job." >&2
        exit 1
    fi
}

# submit NAME SBATCH_OPTIONS... : submits the job script read from stdin.
submit() {
    local name=$1
    shift
    local job mail=()
    if [[ -n "${DOPFN_MAIL:-}" ]]; then
        mail=(--mail-type=END,FAIL --mail-user="$DOPFN_MAIL")
    fi
    # --nodes=1: without it, SLURM on hydra spreads "N CPUs" over N nodes (one GPU on each).
    # DOPFN_AFTER=<jobid>[:<jobid>...]: start only after these jobs have ended (chains runs).
    local after=()
    if [[ -n "${DOPFN_AFTER:-}" ]]; then
        [[ "$DOPFN_AFTER" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo "DOPFN_AFTER must be job ids separated by ':'" >&2; exit 1; }
        after=(--dependency="afterany:$DOPFN_AFTER")
    fi
    local constraint=()
    [[ -z "${DOPFN_CONSTRAINT:-}" ]] || constraint=(--constraint="$DOPFN_CONSTRAINT")
    job=$(sbatch --parsable --nodes=1 --job-name="dopfn-$name" --output="logs/$name-%j.out" \
        ${mail[@]+"${mail[@]}"} ${after[@]+"${after[@]}"} ${constraint[@]+"${constraint[@]}"} "$@")
    [[ -z "${DOPFN_AFTER:-}" ]] || echo "Job $job starts after job(s) $DOPFN_AFTER have ended."
    echo "Submitted job $job ($name). Log: logs/$name-$job.out"
    if [[ -n "${DOPFN_MAIL:-}" ]]; then
        echo "An email goes to $DOPFN_MAIL when the job ends or fails."
    fi
    echo "Check it with: bash cluster/hydra.sh status"
}

header='#!/bin/bash
set -euo pipefail
echo "job ${SLURM_JOB_ID} on $(hostname) at $(date), commit $(git rev-parse --short HEAD)"
# Apptainer only mounts $HOME, /tmp and the current folder; make the shared datasets visible too.
if [[ -d /home/space ]]; then export APPTAINER_BINDPATH=/home/space; fi'

cmd=${1:-}
[[ -n "$cmd" ]] || usage
shift

case "$cmd" in
artifacts)
    # The authors' pre-trained Do-PFN (ms2 reference, ~110 MB). Runs here on the login node.
    if [[ -f Do-PFN/artifacts/dopfn_model.pkl ]]; then
        echo "Do-PFN weights already in Do-PFN/artifacts."
        exit 0
    fi
    src=$(mktemp -d /tmp/dopfn-artifacts-XXXX)
    git clone --quiet --filter=blob:none --no-checkout "$DO_PFN_URL" "$src"
    git -C "$src" sparse-checkout set artifacts
    git -C "$src" checkout --quiet "$DO_PFN_COMMIT"
    mkdir -p Do-PFN/artifacts
    cp "$src"/artifacts/*.pkl "$src"/artifacts/*.cpkt Do-PFN/artifacts/
    rm -rf "$src"
    echo "Do-PFN weights ready in Do-PFN/artifacts."
    ;;

setup)
    image=$SIF def=cluster/dopfn.def job_name=setup
    if [[ "${1:-}" == --tabpfn ]]; then
        image=$TABPFN_SIF def=cluster/dopfn-tabpfn.def job_name=setup-tabpfn
    fi
    if [[ -f "$image" ]]; then
        echo "Container already exists: $image (delete it to rebuild after dependency changes;"
        echo "not while jobs use it: build under another name via DOPFN_SIF / DOPFN_TABPFN_SIF)."
        exit 0
    fi
    mkdir -p "$(dirname "$image")"
    submit "$job_name" --partition=cpu-2h --ntasks-per-node=4 <<EOF
$header
# The bind path set in the header breaks the build: /home/space does not exist in the image yet.
unset APPTAINER_BINDPATH
export APPTAINER_CACHEDIR=/tmp/\$USER-apptainer-cache APPTAINER_TMPDIR=/tmp
apptainer build "$image" $def || apptainer build --fakeroot "$image" $def
echo "Container ready: $image"
EOF
    ;;

test)
    # --tabpfn: run the tests in the TabPFN container (also covers the S-/T-learner and the
    # authors' Do-PFN, which are skipped in the main container).
    # --long: 2 h CPU partition (the full suite in the TabPFN container needs more than 15 min);
    # remaining arguments go to pytest (e.g. one test file).
    image=$SIF job_name=test partition=cpu-test
    while [[ "${1:-}" == --tabpfn || "${1:-}" == --long ]]; do
        if [[ "$1" == --tabpfn ]]; then image=$TABPFN_SIF job_name=test-tabpfn; else partition=cpu-2h; fi
        shift
    done
    [[ -f "$image" ]] || { echo "No container at $image yet. Run 'bash cluster/hydra.sh setup' first (--tabpfn for the TabPFN container)." >&2; exit 1; }
    submit "$job_name" --partition=$partition --ntasks-per-node=4 <<EOF
$header
apptainer exec "$image" python -m pytest -q -rs $*
EOF
    ;;

data)
    need_container
    submit data --partition=cpu-2h --ntasks-per-node=2 <<EOF
$header
src=\$(mktemp -d /tmp/dopfn-data-XXXX)
git clone --quiet --depth 1 --filter=blob:none --sparse $DO_PFN_URL "\$src/Do-PFN"
git -C "\$src/Do-PFN" sparse-checkout set data/prior_sampling
mkdir -p "$DOPFN_CASE_STUDY_ROOT" || { echo "Cannot create $DOPFN_CASE_STUDY_ROOT (no write access?). Ask the cluster admins, or set DOPFN_CASE_STUDY_ROOT to a folder you own." >&2; exit 1; }
apptainer exec "$SIF" python scripts/generate_data.py case-studies \\
    --source "\$src/Do-PFN/data/prior_sampling" --out "$DOPFN_CASE_STUDY_ROOT"
chmod -R a+rX "$DOPFN_CASE_STUDY_ROOT"
echo "Case studies ready in $DOPFN_CASE_STUDY_ROOT"
EOF
    ;;

smoke)
    need_container
    submit smoke --partition=gpu-test --gpus-per-node=1 --ntasks-per-node=4 <<EOF
$header
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --nv "$SIF" python scripts/train.py --config configs/train/debug.yaml \\
    --device cuda --num-workers 2 --max-minutes 10 --out-dir outputs/train/smoke
echo "Smoke test passed: outputs/train/smoke"
EOF
    ;;

train-pack)
    need_container
    # Several training runs in one job, one GPU each: the teaching partitions limit the number of
    # jobs per account (2h: 2, 5h: 2, 2d: 1, 7d: 1), not the GPUs per job. Each run is NAME:SEED:CONFIG
    # (as train --name NAME --seed SEED CONFIG), with its own log logs/train-NAME-JOBID.out. Runs
    # continue from their checkpoint, so the same pack again (DOPFN_AFTER) continues all of them.
    use_partition 2h
    cpus_per_run=4  # 3 data workers: our prior needs ~7 ms per dataset, far below a training step
    label="" runs=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --partition) use_partition "${2:-}"; shift ;;
        --cpus-per-run)
            cpus_per_run=${2:-}
            [[ "$cpus_per_run" =~ ^[1-9][0-9]*$ ]] || { echo "--cpus-per-run needs a number" >&2; exit 1; }
            shift
            ;;
        --label)
            label=${2:-}
            [[ "$label" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--label needs letters, digits, - or _" >&2; exit 1; }
            shift
            ;;
        -*) echo "Unknown option: $1" >&2; exit 1 ;;
        *) runs+=("$1") ;;
        esac
        shift
    done
    [[ -n "$label" && ${#runs[@]} -gt 0 ]] || { echo "Need --label and at least one NAME:SEED:CONFIG" >&2; exit 1; }
    launches=""
    for i in "${!runs[@]}"; do
        IFS=: read -r name seed config <<<"${runs[$i]}"
        [[ "$name" =~ ^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)?$ ]] || { echo "Bad run name in ${runs[$i]}" >&2; exit 1; }
        [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Bad seed in ${runs[$i]}" >&2; exit 1; }
        [[ -f "$config" ]] || { echo "Config not found: $config" >&2; exit 1; }
        log="logs/train-${name//\//-}-\${SLURM_JOB_ID}.out"
        launches+="(export CUDA_VISIBLE_DEVICES=\${gpus[$i]}; echo \"run $name on GPU \${gpus[$i]}\"; nvidia-smi -i \${gpus[$i]} --query-gpu=name --format=csv,noheader || true; apptainer exec --nv \"$SIF\" python scripts/train.py --config \"$config\" --device cuda --resume --max-minutes $minutes --out-dir \"outputs/train/$name\" --num-workers $((cpus_per_run - 1)) --seed $seed; echo \"Results in outputs/train/$name\") > \"$log\" 2>&1 &
pids+=(\$!)
"
    done
    n=${#runs[@]}
    submit "pack-$label" --partition=$partition --gpus-per-node=$n --ntasks-per-node=$((n * cpus_per_run)) --mem=$((n * 8))G <<EOF
$header
IFS=, read -r -a gpus <<<"\${CUDA_VISIBLE_DEVICES}"
echo "GPUs: \${CUDA_VISIBLE_DEVICES}"
pids=()
$launches
failed=0
for pid in "\${pids[@]}"; do wait "\$pid" || failed=1; done
echo "pack done (failed=\$failed)"
exit \$failed
EOF
    ;;

train)
    need_container
    # Default: $GPU-2h (starts sooner); --long: $GPU-5h. The job stops cleanly 15 min before the
    # limit, and the next 'train' continues from the checkpoint.
    # --name NAME: a separate run with its own output folder outputs/train/NAME (default: default),
    # so it can run next to another one.
    # --cpus N: CPU cores to request (default 8).
    # --seed N: override the config seed (ms2: several seeds per model, each with its own --name).
    # --partition 2h|5h|2d|7d: time limit / partition (--long = 5h), see use_partition.
    use_partition 2h
    config=configs/train/default.yaml
    name=default
    cpus=8
    seed_args=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --long) use_partition 5h ;;
        --partition) use_partition "${2:-}"; shift ;;
        --name)
            name=${2:-}
            # One optional subfolder (GROUP/RUN), e.g. pilot-conf/do-pfn-s0 for evaluate-ms2 --config.
            [[ "$name" =~ ^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)?$ ]] || { echo "--name needs letters, digits, - or _ (optionally GROUP/RUN)" >&2; exit 1; }
            shift
            ;;
        --cpus)
            cpus=${2:-}
            [[ "$cpus" =~ ^[1-9][0-9]*$ ]] || { echo "--cpus needs a number, e.g. --cpus 4" >&2; exit 1; }
            shift
            ;;
        --seed)
            [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "--seed needs a number, e.g. --seed 1" >&2; exit 1; }
            seed_args="--seed $2"
            shift
            ;;
        --max-minutes)
            [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "--max-minutes needs a number, e.g. --max-minutes 20" >&2; exit 1; }
            max_minutes=$2
            shift
            ;;
        -*) echo "Unknown option: $1" >&2; exit 1 ;;
        *) config=$1 ;;
        esac
        shift
    done
    [[ -f "$config" ]] || { echo "Config not found: $config" >&2; exit 1; }
    if [[ -n "${max_minutes:-}" ]] && (( max_minutes < minutes )); then minutes=$max_minutes; fi
    job_name=train
    [[ "$name" == default ]] || job_name=train-${name//\//-}
    out_dir=outputs/train/$name
    workers=$((cpus > 2 ? cpus - 2 : 1))  # data-generation processes; the rest is for the main process
    # Only one job per run name: two jobs on the same folder would overwrite each other's checkpoints.
    # Exception: jobs listed in DOPFN_AFTER, because the new job only starts once they have ended.
    existing=$(squeue -h -u "$USER" -n "dopfn-$job_name" -o "%i" | while read -r id; do
        [[ ":${DOPFN_AFTER:-}:" == *":$id:"* ]] || echo "$id"; done | paste -sd ' ' -)
    if [[ -n "$existing" ]]; then
        echo "A training job for '$name' is already queued or running: $existing." >&2
        echo "Wait for it, cancel it (scancel <JOBID>), or start a separate run: train --name <other-name>" >&2
        exit 1
    fi
    submit "$job_name" --partition=$partition --gpus-per-node=1 --ntasks-per-node="$cpus" <<EOF
$header
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --nv "$SIF" python scripts/train.py --config "$config" \\
    --device cuda --resume --max-minutes $minutes --out-dir "$out_dir" --num-workers $workers $seed_args
echo "Results in $out_dir"
EOF
    ;;

evaluate)
    need_container
    # Scores the trained model of run NAME and the baselines on held-out prior data and the case
    # studies (needs the 'data' step).
    name=default
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --name)
            name=${2:-}
            [[ "$name" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "--name needs a name of letters, digits, - or _" >&2; exit 1; }
            shift
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
        esac
        shift
    done
    checkpoint=outputs/train/$name/checkpoint_best.pt
    [[ -f "$checkpoint" ]] || { echo "No trained model at $checkpoint. Run 'train' first (same --name)." >&2; exit 1; }
    [[ -d "$DOPFN_CASE_STUDY_ROOT" ]] || { echo "No case studies in $DOPFN_CASE_STUDY_ROOT. Run 'bash cluster/hydra.sh data' first." >&2; exit 1; }
    job_name=evaluate
    [[ "$name" == default ]] || job_name=evaluate-$name
    submit "$job_name" --partition=$GPU-2h --gpus-per-node=1 --ntasks-per-node=4 <<EOF
$header
apptainer exec --nv "$SIF" python scripts/evaluate.py --config configs/eval/default.yaml \\
    --checkpoint "$checkpoint" --out-dir "outputs/eval/$name" --plot
echo "Evaluation done: outputs/eval/$name"
EOF
    ;;

evaluate-ms2)
    # ms2: every method and seed of configs/eval/ms2.yaml on the prior test set and the case studies,
    # in the TabPFN container on a GPU. Optional: the methods to run (default: all). Skips what is
    # done and Do-PFN / Dont-PFN seeds without a checkpoint, so run it again after more training.
    [[ -f "$TABPFN_SIF" ]] || { echo "No container at $TABPFN_SIF. Run 'bash cluster/hydra.sh setup --tabpfn' first." >&2; exit 1; }
    [[ -f Do-PFN/artifacts/dopfn_model.pkl ]] || { echo "No Do-PFN weights. Run 'bash cluster/hydra.sh artifacts' first." >&2; exit 1; }
    # --partition 2h|5h|2d|7d (default 2h); --cpu: a CPU node (enough for group-means and
    # do-pfn-authors, which runs on the CPU anyway); --config FILE: another eval config (e.g. a pilot).
    # --cpus N: CPU cores (default 4). Do-PFN / Dont-PFN evaluations run well on CPU nodes
    # (--cpu --cpus 16), which keeps the few GPU job slots for training.
    use_partition 2h
    methods=() eval_config=configs/eval/ms2.yaml cpus=4
    slurm_gpu=(--gpus-per-node=1) device=cuda nv=--nv
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --partition) use_partition "${2:-}"; shift ;;
        --cpu) partition=cpu-2h slurm_gpu=() device=cpu nv="" ;;
        --cpus)
            cpus=${2:-}
            [[ "$cpus" =~ ^[1-9][0-9]*$ ]] || { echo "--cpus needs a number" >&2; exit 1; }
            shift ;;
        --config)
            eval_config=${2:-}
            [[ -f "$eval_config" ]] || { echo "Config not found: $eval_config" >&2; exit 1; }
            shift ;;
        -*) echo "Unknown option: $1" >&2; exit 1 ;;
        *) methods+=("$1") ;;
        esac
        shift
    done
    job_name=evaluate-ms2
    [[ "$eval_config" == configs/eval/ms2.yaml ]] || job_name=evaluate-$(basename "$eval_config" .yaml)
    [[ ${#methods[@]} -eq 0 ]] || job_name=$job_name-$(IFS=-; echo "${methods[*]}")
    method_args=""
    [[ ${#methods[@]} -eq 0 ]] || method_args="--methods ${methods[*]}"
    submit "$job_name" --partition="$partition" ${slurm_gpu[@]+"${slurm_gpu[@]}"} --ntasks-per-node="$cpus" <<EOF
$header
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export OMP_NUM_THREADS=$cpus MKL_NUM_THREADS=$cpus  # torch would otherwise start one thread per core of the node
apptainer exec $nv "$TABPFN_SIF" python scripts/evaluate_ms2.py --config $eval_config \\
    --device $device $method_args
echo "ms2 evaluation done ($eval_config)"
EOF
    ;;

status)
    squeue -u "$USER" -o "%.10i %.20j %.10T %.10M %.12P %R"
    # Jobs that have not started yet have no log file.
    while read -r id name state reason; do
        [[ "$name" == dopfn-* && "$state" == PENDING ]] || continue
        if [[ "$reason" == PartitionConfig ]]; then
            echo "-> Job $id ($name) cannot start: this account may not use the job's partition (PartitionConfig)."
            echo "   Waiting does not help. See 'A job stays PENDING' in cluster/README.md."
        else
            echo "-> Job $id ($name) is waiting in the queue; its log appears when it starts."
        fi
    done < <(squeue -h -u "$USER" -o "%i %j %T %r")
    newest=$(ls -t logs/*.out 2>/dev/null | head -n 1 || true)
    if [[ -n "$newest" ]]; then
        echo
        echo "== newest log: $newest (last 15 lines)"
        tail -n 15 "$newest"
    fi
    ;;

*)
    usage
    ;;
esac
