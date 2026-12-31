# MLX on CUDA (rented RTX 4090, Vast.ai): compatibility and benchmark, 2026-12-31

**Setup:**
- MLX 0.33.0 and mlx-lm 0.32.2, the same versions as the Mac.
- The CUDA 12 build failed: its run-time compiler (NVRTC 12.9) could not parse the instance's CUDA 13.2 headers, so every kernel failed to compile.
- The CUDA 13 build (`mlx[cuda13]==0.33.0` → `mlx-cuda-13`) reused the CUDA 13 libraries PyTorch had installed. Only one package was downloaded, in 27 s.
- Instance: 49 GB GPU, 16 GB disk (`/workspace` not persistent), 171 GiB container memory limit.

**Numerical compatibility** (`scripts/backend_check.py`; `backend_check_mac.npz` vs `backend_check_cuda.npz`; same seeds and inputs). Max relative differences:

| Quantity | Difference |
|---|---|
| Loss | 6.6e-5 |
| Parameters after 3 learner Adam steps | 2.6e-4 |
| Gradients | 1.8e-3 |
| Logits | 2.1e-3 |
| 8-bit quantised logits | 1.9e-3 |
| Snapshot statistics | 3.7e-4 |
| Snapshot sketches | 2.4e-3 |
| Matrix product | 8.0e-4 (likely reduced-precision float32 matmul on CUDA) |

Random number generation is identical. The numbers agree to floating-point tolerance, not bit for bit.

**Task-level consequence:** zoo learner 3 trained on CUDA scores learning .396 / retention .219, against .417 / .063 on the Mac. Small numeric differences compound through training and greedy decoding. **Results from different machines are therefore never paired in one comparison**: baselines are re-run on the machine that runs the comparison.

**Speed** (`bench.json`; Mac figures from `results/modelrsi/gen_profile`, `step5/d1_zoo.jsonl`):

| | Mac M5 | RTX 4090 |
|---|---|---|
| One learner practice stream (learner 3) | 173.3 s | 82.5 s (first run, includes kernel compilation) |
| One generation, bf16, K 6 | 42.3 s | 18.6 s on a fresh server; 9.6 s warm |
| Thinking decode | about 30 tokens/s | about 100 tokens/s |
| Candidate decode | 16.6 s | about 4.0 s |
| Peak memory: generator / learner | 7.8 GB / — | 7.6 GB / 5.6 GB |
| Verifier test suite (CPU) | 1.8 s | 5.8 s |
