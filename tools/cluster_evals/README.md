# Validation + correctness curves (laptop cluster)

Hand this folder to the **head-node agent**. Goal:

1. Regenerate train + **validation loss** CSVs (next-token CE on a holdout)
2. Run **correctness eval** on each final checkpoint (generate asm → compile → pass saved tests)
3. Upload **only the CSVs** to Google Drive

## Deliverable

Upload every `*.csv` under:

```text
~/evals/transformer/data/curves/
```

into:

```text
https://drive.google.com/drive/folders/1zK-DK7rL8BNGV2H9yLrgKF1WtSorpZ2J
```

Folder id: `1zK-DK7rL8BNGV2H9yLrgKF1WtSorpZ2J`

### Metrics

| Metric | Meaning | CSV |
|--------|---------|-----|
| `loss` / `val_loss` | next-token cross-entropy (every step) | `*_loss_*.csv` |
| `syntax_rate` | generated asm assembles with gcc | `correctness_*.csv` |
| `link_rate` | assembles + links with the test driver | `correctness_*.csv` |
| `run_rate` | linked binary runs without crash/timeout | `correctness_*.csv` |
| `return_rate` | fraction of test-case return values that match | `correctness_*.csv` |
| `array_rate` | fraction of mutable-array dumps that match | `correctness_*.csv` |
| `pass_rate` | strict full-output match on saved tests | `correctness_*.csv` |

Validation loss is the smooth training curve. The graded correctness rates are the real “is it compiling / returning right?” picture — not just yes/no.

## What the head agent should do

1. Copy `run_all_curves.sh` to the head node (e.g. `~/evals/run_all_curves.sh`).
2. Prerequisites (same as prior cluster runs):
   - prepared tokens: `/home/gpgpup/project/data_big`
   - JSONL with tests: `/home/gpgpup/project/dataset_combined.jsonl` (or set `JSONL=...`)
   - `~/hosts` with one LAN IP per laptop
   - passwordless SSH; OpenMPI + CUDA where needed
3. Run:

```bash
chmod +x ~/evals/run_all_curves.sh
DATA=/home/gpgpup/project/data_big \
JSONL=/home/gpgpup/project/dataset_combined.jsonl \
HOSTFILE=~/hosts \
NP=4 \
CORRECTNESS_LIMIT=64 \
~/evals/run_all_curves.sh
```

4. Upload **only** `~/evals/transformer/data/curves/*.csv` to the Drive folder. Skip checkpoints.

## Expected CSV outputs

Loss curves (header `step,loss,val_loss,seq_len,example`):

- `adamw_serial_loss_1000.csv`
- `adamw_mpi_loss_250.csv`
- `adamw_cuda_1000.csv`
- `mpi_cuda_4x_loss_1000.csv`

Correctness summary (header
`step,total,generated_rate,syntax_rate,link_rate,run_rate,return_rate,array_rate,pass_rate,ckpt`):

- `correctness_serial.csv`
- `correctness_mpi.csv`
- `correctness_cuda.csv`
- `correctness_mpi_cuda.csv`

Optional per-example detail files `correctness_*_details.csv` may be uploaded too
(includes per-example `valid_syntax/links/runs/return_frac/array_frac/exact_pass`).

## Useful overrides

```bash
SKIP_CORRECTNESS=1 ./run_all_curves.sh          # loss curves only
CORRECTNESS_LIMIT=16 ./run_all_curves.sh        # cheaper correctness
SKIP_SERIAL=1 SKIP_MPI=1 ./run_all_curves.sh
STEPS_SERIAL=50 VAL_BATCHES=8 CORRECTNESS_LIMIT=8 ./run_all_curves.sh  # smoke
```

## Notes

- Correctness: model generates asm from `c`, then the same gcc+driver checks as neural-compiler-dataset `test.py`.
- Do not raise `--val-every`; every-step val loss is intentional.
- Generate/correctness uses the CPU `transformer` binary on each checkpoint (weights are portable).
