# Multi-GPU training on a wired LAN

Assumes: identical Fedora laptops, same GPU, wired to one router.
Same username on every laptop, project at `~/transformer`, dataset at `~/mpi_data`.

## One-time setup (per laptop)

**1. Same OpenMPI everywhere** (identical version matters):

```bash
sudo dnf install -y openmpi
echo 'export PATH=/usr/lib64/openmpi/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
mpirun --version   # must print the same version on all laptops
```

**2. Turn off the firewall** (private lab LAN - the one thing that silently kills MPI):

```bash
sudo systemctl disable --now firewalld
```

**3. Passwordless SSH to every other laptop** (from each laptop):

```bash
ssh-keygen -t ed25519 -N ""        # skip if you already have a key
ssh-copy-id <user>@192.168.1.102   # repeat for each other laptop's LAN IP
```

**4. Build on each laptop** (needs nvcc; identical GPU -> identical arch):

```bash
cd ~/transformer && make mpi-cuda
```

The GPU architecture is detected automatically from
`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` (sm_75 if no GPU
is found); force one with `make mpi-cuda CUDA_ARCH=sm_XX`.

**5. Same dataset everywhere:**

```bash
rsync -a ~/mpi_data/ <user>@192.168.1.102:mpi_data/   # repeat per laptop
```

## Every training run

**1. Make a hostfile once** (`~/hosts`), one line per laptop, LAN IPs not names:

```
192.168.1.101 slots=1
192.168.1.102 slots=1
```

**2. Run from any one laptop** (it becomes the head):

```bash
cd ~/transformer
mpirun --hostfile ~/hosts -np 2 --wd . ./transformer_mpi_cuda \
    --data ~/mpi_data --steps 20000 --lr 0.001 \
    --dim 128 --context 512 --layers 4 --heads 4 \
    --ckpt ~/model.ckpt --log ~/train_loss.csv
```

`-np` = number of laptops (one rank per GPU).
The checkpoint is written by the laptop you launched from.

**3. Watch it:** losses print every 10 steps; `~/train_loss.csv` has the
full curve. Ctrl-C kills the whole job cleanly.

## If something hangs at startup (90% of MPI problems)

The head node advertising wrong addresses (docker bridges, WiFi).
Pin it to the LAN interface:

```bash
ip -4 addr | grep "inet 192.168"    # note the interface name, e.g. enp3s0
mpirun --hostfile ~/hosts ... --mca prte_if_include enp3s0
```

Add that flag permanently to your run command once it works.

## Notes

- Optimizer is AdamW always (β1 0.9, β2 0.95); `--wd F` tunes the decay
  (`--wd 0` disables).

- Every checkpoint save also writes the AdamW moments to `<ckpt>.adam`
  (about 2x the checkpoint size). `--resume CKPT` picks up `CKPT.adam`
  if it exists, so training continues with the same optimizer state;
  without it (older checkpoints) the moments start at zero. Rank 0 reads
  the file and broadcasts it, so it only needs to exist on the head node.
  Keep `--start-step` equal to the step the checkpoint was saved at;
  a mismatch prints a warning.

- Each laptop builds its own binary (GPU arch can differ per node),
  so never copy binaries between laptops - build with `make mpi-cuda` locally.
- Gradients are averaged across laptops every step
  (effective batch size = number of laptops).
- Over Tailscale instead of LAN it can work, but multi-homed nodes
  advertise unreachable addresses that stall the MPI handshake;
  the wired LAN avoids that entirely.
