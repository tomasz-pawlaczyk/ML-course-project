# Learned Representations of Wafer Maps

This folder contains Eneko's experiments comparing learned wafer-map
representations with 61 handcrafted features, together with a supervised
CNN classifier.

## 1. Dataset and preprocessing

Shared dataset: `data/WM-811k Wafermap/LSWMD_patterns.pkl`.

The dataset contains 25,411 wafers from eight defect classes.

| Partition | Folds | Wafers |
|---|---|---:|
| Development | 1–4 | 20,569 |
| Training in fixed-validation experiments | 1–3 | 15,489 |
| Validation in fixed-validation experiments | 4 | 5,080 |
| Test | 0 | 4,842 |

Relevant columns include `waferMap`, `failureType`, `origIndex`,
`lotName`, `fold`, and the handcrafted features. The experiments check
wafer and lot separation.

`wafer_preprocessing.py` preserves pixel categories:

- 0: background.
- 1: good die.
- 2: defective die.

Maps exceeding 128 × 128 are reduced proportionally using nearest-neighbour
interpolation. Centred background padding produces the final 128 × 128
input. Smaller maps are not enlarged.

The custom autoencoder and CNN use three one-hot channels.
The custom encoder produces 64-dimensional embeddings.

The frozen pretrained extractors receive RGB maps with their respective
preprocessing, rather than one-hot inputs.

## 2. Environment and installation

Original environment: Python 3.12.15, macOS arm64, CPU execution.

| File | Purpose |
|---|---|
| `requirements.txt` | Recorded versions of main dependencies and notebook tools |
| `environment_snapshot.txt` | Full package snapshot of the original environment |
| `environment.json` | Platform, package versions, and installation verification |

Installation from `requirements.txt` was verified in a separate clean
environment on macOS arm64 with Python 3.12.15. Both `pip check` and all
required imports passed. Keras used the TensorFlow backend.

This verification does not establish compatibility with every platform
or prove that every notebook executes successfully from start to finish.

From the repository root, create a new environment if needed:

```bash
python3.12 -m venv PEOPLE_WORK_FOLDERS/ENEKO/.venv
PEOPLE_WORK_FOLDERS/ENEKO/.venv/bin/python -m pip install -r PEOPLE_WORK_FOLDERS/ENEKO/requirements.txt
PEOPLE_WORK_FOLDERS/ENEKO/.venv/bin/python -m pip check
```

These commands target macOS/Linux. In VS Code, select this environment's
Python interpreter as the notebook kernel. Do not recreate an existing
working environment merely to inspect saved results.

ImageNet weights may require an Internet download on first use.

## 3. Paths and experiment selection

Run notebooks from the repository root or one of its subdirectories.
Root discovery uses `data` and `PEOPLE_WORK_FOLDERS/ENEKO`, rather than
a personal filesystem path.

`experiment_paths.json` selects input directories under `artifacts`:

| Key | Experiment |
|---|---|
| `phase4` | Five-epoch baseline and weighted autoencoders |
| `phase5` | Exploratory classification and handcrafted feature selection |
| `phase6` | Cross-validation and RF hyperparameter search |
| `phase6b` | Frozen pretrained extractors and RF search |
| `phase7` | Final training, test evaluation, and embedding export |
| `early_stopping` | Autoencoder selected by validation reconstruction loss |

Selection is explicit; the most recent directory is not selected
automatically.

Training creates new timestamped output directories. To use a new run:

1. Finish the producing notebook and verify its outputs.
2. Record its output directory.
3. Update the corresponding key in `experiment_paths.json`.
4. Restart the consuming notebook's kernel and run it from the beginning.

Keep models, configurations, caches, and predictions from each run
together. Do not replace historical model files with newly trained ones.

In full executions, notebooks 04 and 06 use their current session's run
for final history inspection and embedding export, respectively.
From a fresh kernel, those inspection cells use the configured run.
Execute the initial experiment-selection cell before standalone inspection.

## 4. Notebook overview

| Notebook | Purpose | Required inputs | Main outputs |
|---|---|---|---|
| `01_data_exploration.ipynb` | Explore partitions, map sizes, and preprocessing choices | Dataset | Tables, checks, and visualisations |
| `02_autoencoder.ipynb` | Build and compare unweighted/weighted autoencoders | Dataset and preprocessing module | Models, histories, and metrics in `phase4_*` |
| `03_embedding_classification.ipynb` | Evaluate embeddings with LR, SVM, and RF; compare representations | Dataset and phase 4 models | Classifiers, configuration, and results in `phase5_*` |
| `04_cross_validation.ipynb` | Train fold-specific encoders and tune RF | Dataset and phase 5 configuration | Fold models, caches, OOF predictions, and evaluation plan in `phase6_*` |
| `05_pretrained_models.ipynb` | Evaluate frozen MobileNetV2 and EfficientNetB0 representations | Dataset, phase 6 results/plan, and ImageNet weights | Feature caches, RF results, and extended plan in `phase6b_*` |
| `06_final_evaluation.ipynb` | Train final models, evaluate fold 0, and export embeddings | Dataset, phase 6B plan and feature caches | Models, test results, figures, and embedding CSV in `phase7_*` |
| `07_autoencoder_early_stopping.ipynb` | Study reconstruction with early stopping | Dataset and preprocessing module | Best autoencoder, curves, and reconstructions in `early_stopping_*` |
| `08_supervised_cnn.ipynb` | Fine-tune the encoder with an eight-class softmax output | Dataset, early-stopping model/configuration, and phase 7 results | Best CNN, curves, reports, and comparisons in `supervised_cnn_*` |
| `09_embedding_clustering.ipynb` | Compare handcrafted features and autoencoder embeddings using K-Means, Ward clustering, DBSCAN, and t-SNE | Dataset and phase 7 embedding CSV | Configurations, assignments, ARI/NMI results, models, and figures in `embedding_clustering_*` |

Notebook numbers and phase numbers are different: for example, notebook
06 implements phase 7.

Use a fresh kernel for each notebook. File dependencies are intentional;
sharing variables between notebooks is not required.

## 5. Inspecting existing results

No training is required to read:

- Saved notebook outputs.
- CSV metrics, classification reports, and confusion matrices.
- JSON configurations and training summaries.
- PNG/PDF figures.
- `wafer_embeddings_final.csv` and its accompanying README.

Opening a notebook does not train a model. Executing all cells may
start training and create new experiment directories.

The exported embedding table contains 25,411 rows and 67 columns:
`origIndex`, `fold`, `failureType`, and `emb_01` through `emb_64`.
Metadata columns must not be used as classifier input features.

## 6. Execution order

Before a full execution, save files, select the correct kernel, review
the experiment configuration, and restart the kernel.

Main sequence:

1. Run 01 for data exploration.
2. Run 02; select its output using `phase4` if using the new models.
3. Run 03; update `phase5`.
4. Run 04; update `phase6`.
5. Run 05; update `phase6b`.
6. Run 06; update `phase7`.

Additional sequence:

1. Run 07; update `early_stopping`.
2. Run 08, using phase 7 results for its final comparison.
3. Run 09 after the phase 7 embedding CSV is available. Notebook 09 does not depend on notebooks 07 or 08.

Notebook 07 does not require rerunning notebooks 02–06.
Notebook 08 requires the trained early-stopping encoder.
Its final comparison also requires the phase 7 test results.

Notebook 09 reads `wafer_embeddings_final.csv` from the directory selected
by `phase7` in `experiment_paths.json`. It does not need the autoencoder
model or the original NPZ embedding caches when that CSV is available.
It creates a separate `embedding_clustering_*` output directory.

Some original configurations and models are already included in Git,
allowing later stages to use them without repeating all earlier stages.

Do not tune configurations using test results. Repeating an evaluation
for reproducibility does not turn the test set into development data.

## 7. Missing models and caches

Some binary artifacts exist on the original computer but are not tracked
in Git. Their parent directories may still contain configurations and
metrics in a repository download.

| Artifact | Producer | Consumer or use |
|---|---|---|
| Original phase 4 baseline/weighted models | 02 | 03; these original models are included in Git |
| `fold_*/weighted_epoch5.keras` | 04 | Fold-specific embedding extraction |
| `fold_*/embeddings_for_search.npz` | 04 | RF hyperparameter search |
| `mobilenetv2_development_features.npz` | 05 | 06 |
| `efficientnetb0_development_features.npz` | 05 | 06 |
| `final_training_embeddings.npz` and `final_test_embeddings.npz` | 06 | Final embedding CSV export |
| Final autoencoder, RF classifiers, and probability arrays | 06 | Reloading models and predictions |
| Early-stopping `best_autoencoder.keras` | 07 | CNN initialisation in 08 |
| `best_supervised_cnn.keras` and CNN probability arrays | 08 | Reloading the CNN and its predictions |
| Clustering scalers and K-Means models | 09 | Reloading fitted clustering pipelines; regenerated during a full run of 09 |

Regenerate missing artifacts using their producing notebook.
If regeneration creates a new directory, update the corresponding
experiment selection before running consumers.

Regeneration repeats the procedure; it does not guarantee byte-for-byte
recovery of the original artifacts.

## 8. Experimental interpretation

Distinguish these three training procedures:

- Five-epoch autoencoder: used in the original representation comparisons
  and the final exported embeddings.
- Early-stopping autoencoder: trained on folds 1–3 and validated on fold 4;
  original selected epoch: 11.
- Supervised CNN: initialised from the early-stopping encoder and
  fine-tuned using labels; original selected epoch: 28.

Final RF models used 20,569 training wafers from folds 1–4.
The CNN used 15,489 training wafers from folds 1–3, with fold 4 reserved
for epoch selection. This difference limits direct comparison.

Test results for the earlier methods had already been observed when
the early-stopping and CNN experiments were added. Preserve this
chronology when reporting the work.

The final exported embeddings come from an encoder trained on folds 1–4.
They must not replace fold-specific embeddings in development
cross-validation.

Seeds and recorded versions help reproduce the procedure. Exact numerical
agreement across hardware and software environments is not guaranteed.

## 9. Verification status

Completed:

- Original environment and dependency versions recorded.
- Original environment passes `pip check`.
- Clean installation, dependency checks, and imports verified on macOS arm64.
- Notebooks 01–08 passed notebook-format and Python-syntax checks.
- Notebook 09 also passed format and syntax checks; its eight code cells
  and Markdown conclusions were verified as saved.
- Personal repository paths replaced with root discovery.
- Experiment inputs centralised in `experiment_paths.json`.
- All 28 inspected input/artifact files exist on the original computer;
  13 of these are not tracked in Git.
- Model save/load checks documented in the experiments.
- Notebook 02 now includes explicit metric recalculation after five epochs.
  The inserted cell passes syntax checks but has not yet been executed.

- Clustering experiments completed: K-Means, Ward hierarchical clustering,
  DBSCAN, held-out K-Means evaluation, and paired t-SNE visualisations.
  Results and figures were saved.

Still pending:

- Runtime verification of the newly inserted evaluation cell.
- Sequential execution verification of the corrected notebooks and
  their file dependencies. Syntax checks do not replace execution tests.

The README documents how to execute the work; it does not claim that a
complete fresh execution of every corrected notebook has been verified.

## 10. Clustering comparison

Notebook `09_embedding_clustering.ipynb` compares the 61 handcrafted
features with the 64-dimensional embeddings exported by notebook 06.
These embeddings come from the five-epoch autoencoder trained on folds
1–4, not from the later early-stopping autoencoder or supervised CNN.

The recorded run is:
`artifacts/embedding_clustering_20261209_081041_744485/`.

### Protocol

- Check wafer identities, labels, folds, finite values, and lot separation.
- Fit a separate StandardScaler for each representation on the 20,569
  development wafers. Transform test features using those fitted scalers.
- K-Means: k = 2–15, random_state = 42, n_init = 10.
- Agglomerative clustering: eight clusters with Ward linkage.
- DBSCAN: eps = 1.5–5.5 in increments of 0.5 and min_samples = 5, 10, or 20.
- Compare representations using ARI and NMI. DBSCAN evaluation includes
  noise labels (-1).
- Evaluate fitted K-Means models on fold 0 without refitting models or
  scalers. Report both a shared k = 10 and k selected separately for each
  representation using development ARI.
- Plot separate t-SNE projections of the same 5,000 development wafers,
  with the same settings and class colours. Test wafers are excluded.

The clustering algorithms do not receive defect labels during fitting.
However, development labels are used to select configurations through
ARI. Therefore, configuration selection is not label-free.

Ward and DBSCAN results are development comparisons. The held-out
clustering comparison uses K-Means.

### Held-out K-Means results

| Comparison | Representation | k | ARI | NMI |
|---|---|---:|---:|---:|
| Shared configuration | Handcrafted | 10 | 0.2253 | 0.3698 |
| Shared configuration | Embeddings | 10 | 0.0838 | 0.1565 |
| Development-selected k | Handcrafted | 10 | 0.2253 | 0.3698 |
| Development-selected k | Embeddings | 15 | 0.1385 | 0.2300 |

Handcrafted features achieved higher ARI and NMI in these comparisons.
Selecting k separately improved the embedding results but did not close
the gap.

DBSCAN performed poorly on embeddings over the tested grid: all ARI
values were negative, and the highest-ARI configuration assigned about
93.50% of development wafers to one cluster. Equal eps values do not imply
equivalent density neighbourhoods in different feature spaces.

t-SNE is a qualitative visualisation, not a quantitative ranking of
representations. Silhouette scores are not used to compare the two
feature spaces.

These findings concern this encoder, preprocessing, and clustering
protocol; they do not establish that learned representations are
generally inferior to handcrafted features.

Clustering was added after the earlier classification test results had
been observed. Clustering configuration selection used development
results, and test features were not used to fit scalers or models.

### Saved outputs

- Configuration and partition metadata.
- Development search results, cluster assignments, and selected configurations.
- K-Means test metrics, assignments, and contingency tables.
- `development_comparison_summary.csv`.
- `test_results/paired_representation_comparison.csv`.
- t-SNE configuration, sample identities, class counts, coordinates, and figures.
- Fitted scalers and K-Means models generated locally by notebook 09.

CSV, JSON, PNG, and PDF outputs accompany the notebook in the repository.
The local joblib models were excluded from the clustering commit and can
be regenerated by running notebook 09.

This completed experiment does not replace the pending fresh sequential
execution checks listed in Section 9.
