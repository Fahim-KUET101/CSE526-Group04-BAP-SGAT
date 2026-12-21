# Boundary-Aware Pruned Spatial Graph Attention Networks (`BAP-SGAT`) for Scalable Cortical Domain Discovery in Human Brain Spatial Transcriptomics

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fahim-KUET101/CSE526-Group04-BAP-SGAT/blob/main/BAP_SGAT_Master_Verification.ipynb)

---

## Course & Submission Information

| Field | Details |
| :--- | :--- |
| **Course** | CSE 526 — Bioinformatics Algorithms (Fall 2026) |
| **Institution** | Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh |
| **Course Instructor** | Dr. Hasan Mahmud, Department of CSE, Islamic University of Technology (IUT) (`hasan.mahmud@ewubd.edu`) |
| **Group Number** | Group 04 (`CSE526_Fahim_Ifti_Ishmat_Reshma_Group04`) |

### Group Members

| # | Name | Student ID | Institutional Email |
| :-: | :--- | :--- | :--- |
| 1 | Fahim Ahmed Mondal | `2023-2-96-015` | `2023-2-96-015@std.ewubd.edu` |
| 2 | Iftekharul Islam Ifti | `2026-1-96-027` | `2026-1-96-027@std.ewubd.edu` |
| 3 | Ishmat Zaman | `2026-2-96-018` | `2026-2-96-018@std.ewubd.edu` |
| 4 | Reshma Akter | `2026-2-96-016` | `2026-2-96-016@std.ewubd.edu` |

---

## Project Links & Submission Deliverables

- **Overleaf Project (IEEEtran LaTeX Report):** https://www.overleaf.com/project/6b27c9612a71503dac21ffe2
- **Google Drive Main Project Folder (`CSE526_Fahim_Ifti_Ishmat_Reshma_Group04`):** https://drive.google.com/drive/folders/1FMvIj2FRqQcudSbvRWCr18MWGhMagemj?usp=drive_link
- **Related Research Papers Folder (`01_Related_Paper`):** https://drive.google.com/drive/folders/1zQerx2TP1bxb_5OqdgRr0NHs1SvxS0Jn?usp=drive_link
- **GitHub Source Code Repository:** https://github.com/Fahim-KUET101/CSE526-Group04-BAP-SGAT
- **One-Click Google Colab Verification Notebook:** https://colab.research.google.com/github/Fahim-KUET101/CSE526-Group04-BAP-SGAT/blob/main/BAP_SGAT_Master_Verification.ipynb
- **Public Benchmark Dataset (Hugging Face AnnData Mirror):** https://huggingface.co/datasets/Shaow/dlpfc_visium_4slice

---

## Project Overview

Spatially Resolved Transcriptomics (SRT) captures whole-transcriptome gene expression while preserving native 2D tissue coordinates, enabling unsupervised anatomical domain discovery in complex organs such as the human Dorsolateral Prefrontal Cortex (DLPFC, layers `L1`–`L6` and White Matter `WM`). Existing spatial clustering pipelines suffer from four persistent bottlenecks:

1. **Spatial Blindness:** Non-spatial clustering (`K-Means`, `Leiden`) suffers severe salt-and-pepper fragmentation (`ARI ≈ 0.19–0.22`) under >80% RNA capture dropout.
2. **Thin-Layer Over-Smoothing:** Isotropic spatial graph convolutions and multi-hop aggregation blur narrow cortical layers (`L2` and `L4`, spanning only 2–3 Visium spots).
3. **Quadratic Memory & Tooling Crashes:** Dense $O(N^2)$ pairwise spatial graphs require `74.5 GiB` at `100,000` nodes, PyTorch's native `torch.sparse.mm` backward pass allocates `37.25 GiB` at `100k` nodes, and tools like `STAGATE` rely on fragile R/`rpy2`/`mclust` bridges.
4. **Transductive Evaluation & Post-Hoc Smoothing:** Most models evaluate solely on single slides and rely on `k = 50` majority-vote post-smoothing that risks erasing thin layers.

We introduce **Tied Boundary-Aware Pruned Spatial Graph Attention Networks (`BAP-SGAT`)**, a 100% pure-Python PyTorch framework integrating:
- Pure-NumPy raw-count Variance-Stabilizing Transformation (`VST`) for top-3,000 Highly Variable Gene selection with **unscaled** `ln(1 + x)` expression features;
- $O(N \log N)$ strict 1-ring (`k = 6`) `scipy.spatial.cKDTree` spatial graph indexing with degree-floored PCA-30 cosine cross-boundary pruning (`q = 0.15`, `d_min = 3`);
- Symmetric tied-weight Sigmoid-bounded GAT autoencoder (`1.55M` parameters; associative decoder cutting activation memory `5.86×`) powered by a custom exact `ChunkedSparseAgg` PyTorch autograd operator (`gradcheck` verified, `max |Δ∇| ≤ 1.05 × 10⁻⁹`);
- Pure-Python Ward-initialized tied-covariance (`EEE`) Gaussian Mixture clustering with **zero post-hoc smoothing**.

---

## Dataset & Preprocessing Summary

- **Dataset:** SpatialLIBD Human Brain DLPFC (10x Genomics Visium; Maynard et al., *Nature Neuroscience*, 2021 — [DOI: 10.1038/s41593-020-00787-0](https://doi.org/10.1038/s41593-020-00787-0))
- **Public Mirror:** [`Shaow/dlpfc_visium_4slice`](https://huggingface.co/datasets/Shaow/dlpfc_visium_4slice) (AnnData `.h5ad` format, auto-fetched in Colab)
- **Cohort Audited:** Four adjacent Donor 3 sections (`151673`, `151674`, `151675`, `151676`) totaling **14,243 spots**, **33,538 raw genes**, **7 neuropathologist-annotated domains** (`L1`–`L6`, `WM`), and **0 missing labels**.
- **Zero-Leakage Protocol:** Ground-truth labels are strictly excluded from all filtering, VST gene selection, normalization, graph construction, neural training, and clustering. In Experiment 2B (zero-shot inductive transfer), the 3,000 shared HVGs (minimum 30 spots) and tied weights are learned exclusively on Slices `151673`–`151675` (`10,812` spots), and unseen Slice `151676` (`3,431` spots) is projected under `eval()` and `torch.no_grad()` using its own 1-ring graph.

---

## Key Verified Results

| Experiment | Benchmark / Protocol | Key Verified Finding |
| :--- | :--- | :--- |
| **Task 1 (Baselines)** | Non-Spatial K-Means & Leiden (4 Slices, Coords Withheld) | K-Means ARI `0.1889 ± 0.0177` (NMI `0.3278`); Leiden ARI `0.2167 ± 0.0075` (NMI `0.3056`) |
| **Exp 2A (Multi-Slice)** | Raw Tied `BAP-SGAT` (4 Slices, Zero Post-Smoothing) | **4/4 slice win:** Mean ARI `0.3799 ± 0.0428` (**+75.3%** vs. Leiden), NMI `0.5667` (**+85.4%**), PAS `0.0154`, `7/7` layers (~29.3 s/slice); Standalone Slice `151673` raw peak: **0.5237** ARI / **0.6854** NMI |
| **Exp 2B (Zero-Shot)** | Zero-Leakage Train `151673–75` → Unseen `151676` | **0.4835** ARI (**+133.7%** vs. Leiden), **0.6178** NMI, `0.0222` PAS — beats single-slice transductive `151676` (`0.3826`) by **+0.1009 ARI (+26.4%)** |
| **Exp 3A (Ablation)** | Matched 4-Slice GNN Ablation (800 Epochs, Identical Inputs) | `Unpruned Tied SGAT` achieves highest mean (**0.4721 ± 0.1088** ARI, **0.6315** NMI, `0.0057` PAS) > `GraphSAGE-AE` (`0.4414`) > `Isotropic Tied GCN` (`0.4320`); Hard-pruned `BAP-SGAT` (`q = 0.15`) achieves highest single-slice peak on `151673` (**0.5337** ARI; paired *t*-test `p = 0.0493` vs. Leiden) |
| **Exp 3B (Scaling)** | `1,000` → `100,000` Nodes (`3,000` HVGs, T4 GPU) | Sparse graph scales as $O(N^{1.05})$ (`1.69 s`, `239.95 MB` RAM — `180×` faster & `318×` less RAM than dense `304.58 s` / `74.5 GiB` OOM); `ChunkedSparseAgg` runs full `100k` training epochs in **6.14 GB** VRAM (`725 ms/epoch`), avoiding PyTorch's `37.25 GiB` `sparse.mm` crash |
| **Exp 3C (XAI Audit)** | 10-Gene Moran's $I$ & Boundary Attention (`151673`) | All 10 canonical markers (`AQP4`, `CUX2`, `LAMP5`, `RORB`, `PCP4`, `BCL11B`, `CCK`, `MOBP`, `MBP`, `SNAP25`) restored to Moran's $I$ = **0.9561–0.9951** ($Z > 100, p < 10^{-300}$); cross-boundary attention suppressed vs. intra-layer (`0.15142` vs. `0.15446`, one-sided Mann–Whitney `p = 3.35e-3`) |

---

## Reproducibility & Quick-Start Instructions

### One-Click Execution in Google Colab (Recommended)
1. Click the **Open In Colab** badge above (or open `https://colab.research.google.com/github/Fahim-KUET101/CSE526-Group04-BAP-SGAT/blob/main/BAP_SGAT_Master_Verification.ipynb`).
2. Enable GPU acceleration: **Runtime → Change runtime type → T4 GPU**.
3. Select your mode in **Cell 2**:
   - `RUN_MODE = "FULL_BENCHMARK"` *(default, ~6–8 min on T4 GPU)* — reproduces all tables and figures across Task 1 and Experiments 2A, 2B, 3A, 3B, and 3C.
   - `RUN_MODE = "QUICK_VERIFY"` *(~90 sec on T4 GPU)* — fast verification on Slice `151673`, Biological XAI, and `1k → 100k` scaling.
4. Click **Runtime → Run all**. All four `.h5ad` slices download automatically from Hugging Face—no private credentials or manual Google Drive mounting required.

### Software Environment
- **Language & Core Stack:** Python 3.10+, PyTorch (CUDA T4 GPU), NumPy, SciPy (`cKDTree`, `stats`), scikit-learn (`PCA`, `KMeans`, `AgglomerativeClustering`, `GaussianMixture`), `scanpy >= 1.10`, `anndata >= 0.10`, `huggingface_hub`, `leidenalg`, `igraph`, `matplotlib`.
- **Zero External R/PyG Dependencies:** Pure Python / PyTorch implementation (no `rpy2`, R `mclust`, `scikit-misc`, or PyTorch Geometric compiled wheels required).
- **Random Seed:** Fixed global seed `SEED = 42` across NumPy, Python `random`, and PyTorch.

---

## Google Drive Folder Structure

```text
CSE526_Fahim_Ifti_Ishmat_Reshma_Group04/
├── 01_Related_Paper/          # Official DOI/URL index of core spatial transcriptomics & GNN papers
├── 02_Dataset/                # SpatialLIBD cohort audit, Hugging Face mirror links, zero-leakage protocol
├── 03_Source_Code/            # BAP_SGAT_Master_Verification.ipynb & repository/Colab links
├── 04_Results/                # High-DPI experimental plots (9 PNG figures + overview.pdf)
├── 05_Project_Report/         # Final compiled IEEEtran PDF report & Overleaf LaTeX source bundle
├── 06_Presentation/           # Final 14-slide IEEE-grade Presentation.pptx with speaker notes
└── 07_Supplementary_Materials/# Supporting verification artifacts
```

---

## Individual Contributions (CRediT Taxonomy)

- **Fahim Ahmed Mondal (`2023-2-96-015`):** Conceptualization, Methodology, Software (`ChunkedSparseAgg`, Tied `BAP-SGAT` architecture, pure-NumPy VST, pure-Python Ward-EEE clustering), Investigation (Experiments 2A, 2B, 3A, 3B), Writing – Original Draft, Supervision & Project Coordination.
- **Iftekharul Islam Ifti (`2026-1-96-027`):** Data Curation (SpatialLIBD DLPFC Hugging Face ingestion, 4-slice cohort audit, gene symbol & spatial coordinate verification), Software (Task 1 K-Means & Leiden non-spatial baseline pipeline), Validation, Writing – Review & Editing.
- **Ishmat Zaman (`2026-2-96-018`):** Formal Analysis (paired Wilcoxon signed-rank, paired *t*-test, Mann–Whitney *U* statistical verification, empirical Big-$O$ log–log scaling analysis), Visualization (spatial reconstruction maps, ablation plots, scalability charts), Presentation Design, Writing – Review & Editing.
- **Reshma Akter (`2026-2-96-016`):** Biological Validation & Explainability (Experiment 3C canonical cortical biomarker literature mapping, Global Moran's $I$ interpretation, intra-layer vs. cross-boundary attention analysis), Literature Review & Related Work Analysis, Documentation, Writing – Review & Editing.

---

## Ethics & Generative AI Disclosure

- **Ethics Statement:** Secondary computational analysis exclusively on publicly archived, de-identified post-mortem Human Brain DLPFC data (Maynard et al., 2021) and author-generated synthetic scaling tensors; no new human subjects or identifiable private information were involved.
- **Disclosure of Generative AI Use:** Google Gemini was used to assist with LaTeX formatting, manuscript polishing, visualization scripting, and debugging PyTorch sparse backward memory optimization for `ChunkedSparseAgg`. All mathematical derivations, `torch.autograd.gradcheck` exactness checks, dataset audits, statistical tests, and empirical metrics were independently verified end-to-end by the authors on a Google Colab NVIDIA T4 GPU.
