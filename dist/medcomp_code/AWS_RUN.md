# Running everything on AWS

Replace `KEY.pem` and `HOST` (the instance's public DNS). `ubuntu` is the user on Ubuntu AMIs (`ec2-user` on Amazon Linux).

**Instance:** x86_64 with one NVIDIA GPU of 16 GB or more, 8+ vCPUs (the training images are augmented on the CPU), an AWS Deep Learning
AMI (driver already installed), and an EBS root volume of 300 GB or more. Not `g5g` (ARM).

| Folder | Holds | A code upload touches it |
|---|---|---|
| `~/medcomp_code` | the code from the zip | yes |
| `~/medcomp` (`MEDCOMP_ROOT`) | `data_v2`, `models_v2`, `results_v2`, `cache_v2`, `pretrained`, `venv`, `gpu_check`, `run_state.json` | never |

## First time

On the laptop, in the repository: make the zip and upload it.

```bash
python3 scripts/tools/make_code_zip.py
```
```bash
scp -i KEY.pem dist/medcomp_code.zip ubuntu@HOST:~/
```

On the instance: unzip, set up, check the GPU.

```bash
mkdir -p ~/medcomp_code && unzip -oq ~/medcomp_code.zip -d ~/medcomp_code
```
```bash
MEDCOMP_ROOT=$HOME/medcomp bash ~/medcomp_code/setup_aws.sh
```
```bash
source ~/medcomp/activate.sh && python $MEDCOMP_CODE/scripts/run_all.py --gpu_check
```

If a check fails, paste `~/medcomp/gpu_check/report.txt`. If the check has not passed,
the full run performs it first and stops there on a failure.

## Full run

Start (it survives a closed SSH connection):

```bash
tmux new-session -d -s medcomp "bash -c 'source ~/medcomp/activate.sh; python \$MEDCOMP_CODE/scripts/run_all.py 2>&1 | tee -i -a ~/medcomp/console.log; exec bash'"
```

| | |
|---|---|
| Watch | `tmux attach -t medcomp` |
| Detach (keeps running) | press `Ctrl-b`, then `d` |
| Status from any terminal | `source ~/medcomp/activate.sh && python $MEDCOMP_CODE/scripts/run_all.py --status` |
| Report to paste | `source ~/medcomp/activate.sh && python $MEDCOMP_CODE/scripts/run_all.py --error_report` |
| Stop after the current job | `source ~/medcomp/activate.sh && python $MEDCOMP_CODE/scripts/run_all.py --stop after_job` |
| Stop now (loses at most the current epoch or measurement) | `source ~/medcomp/activate.sh && python $MEDCOMP_CODE/scripts/run_all.py --stop now` |

Resume after any stop, crash or reboot: `tmux kill-session -t medcomp` if the old window is still open and `--status` says NOT running, then the same
start command. Retry only what failed: add `--retry_failed` after `run_all.py` in it. Three seeds: add `--seeds 42 43 44` once (it is remembered).

**Before stopping the instance**, run `--stop now` and wait until `--status` says NOT running.

## Uploading a fix

Stop first: benchmark steps start fresh processes, which would otherwise pick up half-new code.

1. Instance: `--stop now`, wait for NOT running.
2. Laptop: `python3 scripts/tools/make_code_zip.py`, then the same `scp`.
3. Instance: the same `unzip` command, then `setup_aws.sh` again (it skips installed packages).
4. Start command as above. If finished jobs depend on the changed code, it lists them and starts nothing until you add one of:
   - `--keep_outdated`: the change does not matter for these results
   - `--redo_outdated`: repeat them (old outputs move to `_superseded/`; add ids or patterns such as `'vit_kd:*'` to repeat only some)

Which stages a change affects is worked out per function and per setting: a benchmark fix never marks training or pruning.
