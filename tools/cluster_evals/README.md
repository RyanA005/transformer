# Validation curve regen (laptop cluster)

Hand this folder to the **head-node agent**. Goal: regenerate train + validation
loss CSVs for the four run types (serial / mpi / cuda / mpi+cuda), then upload
**only the CSVs** to Google Drive.

## Deliverable

Upload every `*.csv` produced under:

```text
~/evals/transformer/data/curves/
```

into this Drive folder (create nothing else unless asked):

```text
https://drive.google.com/drive/folders/1zK-DK7rL8BNGV2H9yLrgKF1WtSorpZ2J
```

Folder id: `1zK-DK7rL8BNGV2H9yLrgKF1WtSorpZ2J`  
Parent project Drive: https://drive.google.com/drive/folders/1DDX6Iawhk5ZIsF9JEPwhNt_6TSsrNu8r

CSV columns: `step,loss,val_loss,seq_len,example`  
`val_loss` is filled every step (smooth curve; runs are slow).

## What the head agent should do

1. Put `run_all_curves.sh` somewhere on the head node (e.g. `~/evals/run_all_curves.sh`).
2. Ensure prerequisites already match prior cluster runs:
   - prepared dataset at `/home/gpgpup/project/data_big` (or set `DATA=...`)
   - `~/hosts` with one LAN IP per laptop (`slots=1`)
   - passwordless SSH between nodes
   - OpenMPI + CUDA/nvcc on nodes that need them
3. Run:

```bash
chmod +x ~/evals/run_all_curves.sh
DATA=/home/gpgpup/project/data_big \
HOSTFILE=~/hosts \
NP=4 \
~/evals/run_all_curves.sh
```

The script will:

- clone/update `https://github.com/RyanA005/transformer` branch `testing/validation-curve` into `~/evals/transformer`
- rsync that tree to worker hosts from `~/hosts` (for mpi+cuda)
- build serial / mpi / cuda / mpi-cuda
- run all four curve jobs
- print the CSV paths to upload

4. Upload **only** the CSVs from `~/evals/transformer/data/curves/*.csv` to the Drive folder above. Skip checkpoints.

## Expected outputs

| Mode | Default steps | Example CSV name |
|------|---------------|------------------|
| serial | 1000 | `adamw_serial_loss_1000.csv` |
| mpi | 250 | `adamw_mpi_loss_250.csv` |
| cuda | 1000 | `adamw_cuda_1000.csv` |
| mpi+cuda | 1000 | `mpi_cuda_4x_loss_1000.csv` |

## Useful overrides

```bash
# skip a mode
SKIP_SERIAL=1 SKIP_MPI=1 ./run_all_curves.sh

# shorter smoke
STEPS_SERIAL=50 STEPS_MPI=20 STEPS_CUDA=50 STEPS_MPI_CUDA=20 VAL_BATCHES=8 ./run_all_curves.sh

# already cloned / built
SKIP_CLONE=1 BUILD=0 PREP_WORKERS=0 ./run_all_curves.sh
```

## Notes for the agent

- Eval every step is intentional; do not “optimize” by raising `--val-every`.
- Do not change model hyperparams unless asked (`dim=128 context=512 layers=4 heads=4 lr=0.001`).
- If mpi+cuda hangs at start, pin the LAN NIC as in the repo `MPI_CUDA_GUIDE.md`.
- Prefer uploading via whatever Drive access you have (MCP / rclone / browser). Filename should stay the CSV basename.
