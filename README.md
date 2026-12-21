# Boundary-Aware Pruned Spatial Graph Attention Networks (`BAP-SGAT`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fahim-KUET101/CSE526-Group04-BAP-SGAT/blob/main/BAP_SGAT_Master_Verification_.ipynb)


**Course:** CSE 526 — Bioinformatics Algorithms, Dept. of CSE, East West University (Fall 2026)  
**Group:** Group 04 (`CSE526_Fahim_Ifti_Ishmat_Reshma_Group04`)  
**Authors:** Fahim Ahmed Mondal (`2023-2-96-015`), Iftekharul Islam Ifti (`2026-1-96-027`), Ishmat Zaman (`2026-2-96-018`), Reshma Akter (`2026-1-96-016`)  
**Instructor / Supervisor:** Hasan Mahmud, Dept. of CSE, Islamic University of Technology (IUT)

---

## One-Click Verification in Google Colab

1. Click the **"Open In Colab"** badge above.
2. Select **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**.
3. Click **Runtime $\rightarrow$ Run all** (no private Drive login required; public `.h5ad` datasets are fetched automatically from Hugging Face `Shaow/dlpfc_visium_4slice`).
   - `RUN_MODE = "FULL_BENCHMARK"` *(default, ~6–8 min on T4 GPU)* reproduces all empirical benchmarks reported in our manuscript (Tasks 1, 2A, 2B, 3A, 3B, 3C).
   - `RUN_MODE = "QUICK_VERIFY"` *(~90 sec on T4 GPU)* runs a fast verification on Slice `151673`, Biological XAI, and `1k -> 100k` scaling.

---

## Key Verified Results

| Experiment | Protocol / Benchmark | Key Finding |
| :--- | :--- | :--- |
| **Task 1 Baselines** | Non-Spatial K-Means & Leiden (4 Slices) | K-Means ARI `0.1889 ± 0.0177`, Leiden ARI `0.2167 ± 0.0075` (salt-and-pepper fragmentation) |
| **Exp 2A (Multi-Slice)** | Raw Tied `BAP-SGAT` (4 Slices, No Post-Smoothing) | **4/4 slice win**: `0.3799 ± 0.0428` ARI (**+75.3%** vs. Leiden), `0.5667` NMI, `0.0154` PAS, `7/7` domains (Peak `151673`: **0.5237** raw ARI / **0.6854** NMI) |
| **Exp 2B (Inductive)** | Zero-Leakage Train `151673–75` $\rightarrow$ Unseen `151676` | **0.4835** ARI (**+133.7%** vs. Leiden), **0.6178** NMI — beats single-slice transductive `151676` (`0.3826`) by `+0.1009` ARI |
| **Exp 3A (Ablations)** | Matched 4-Slice GNN Ablation & Significance | `Unpruned Tied SGAT` (**0.4721** ARI, **0.6315** NMI, `0.0057` PAS) > `GraphSAGE-AE` (`0.4414`) > `Isotropic GCN` (`0.4320`); Hard-Pruned Peak `151673` = **0.5337** (paired *t*-test `p = 0.0493` vs. Leiden) |
| **Exp 3B (Scalability)** | `1k` $\rightarrow$ `100k` Nodes via `ChunkedSparseAgg` | $O(N^{1.05})$ graph (`1.69 s`, `239.95 MB` RAM) & **6.14 GB** peak VRAM at 100k nodes vs. `304.58 s` & `74.5 GiB` OOM dense / `37.25 GiB` PyTorch sparse-backward crash |
| **Exp 3C (Biological XAI)** | 10-Gene Moran's $I$ & Attention Audit (`151673`) | Global Moran's $I$ rises from `-0.020–0.803` (raw) to **0.956–0.995** (all $Z > 100, p < 10^{-300}$); cross-boundary attention suppressed (Mann–Whitney `p = 3.35e-3`) |

---

## Repository Contents
- `BAP_SGAT_Master_Verification.ipynb` — Self-contained pure-PyTorch Google Colab verification notebook
- `README.md` — Project overview, reproducibility instructions, and verified benchmark summary
