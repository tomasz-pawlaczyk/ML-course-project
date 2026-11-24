### Deep learning task: learned representations of wafer maps

### Goal

The classical machine learning tasks in this project describe each wafer map with 61 hand-crafted features (defect density in regions, Radon transform profiles, geometry of the largest defect cluster). These features were designed by people, based on what we think matters for recognising defect patterns.

The goal of this task is to let a neural network learn its own description of a wafer map, without being told what to look for, and to check whether this learned description works better or worse than the hand-crafted one.

The main research question is:

**Do features learned by a neural network describe wafer defect patterns better than hand-crafted features?**

The answer is obtained by running the same classification and clustering algorithms on both representations and comparing the results.

### Core idea: autoencoder and embeddings

An **autoencoder** is a neural network made of two parts:

- the **encoder** takes a wafer map and compresses it into a short vector of numbers, for example 32 values. This vector is called the **embedding**;
- the **decoder** takes the embedding and tries to rebuild the original wafer map from it.

The network is trained to make the rebuilt map as similar as possible to the original. Because all information has to pass through the short embedding, the network is forced to keep only what is essential about the map: where the defects are, what shape they form and how many there are. Random noise cannot be stored and is dropped.

The training does not use the defect labels at all. The correct answer is the input map itself. As a result, wafers with similar defect patterns are expected to receive similar embeddings, even though the network never saw the pattern names.

After training, only the encoder is needed: it turns every wafer map into an embedding, which is then used in the same way as the 61 hand-crafted features.

```
hand-crafted:  wafer map ──[61 designed features]──►  classifier / clustering
deep learning: wafer map ──[encoder → 32 values]───►  classifier / clustering
                                                      (same algorithms, folds and metrics)
```

### Data

- **File:** `data/WM-811k Wafermap/LSWMD_patterns.pkl` – 25,411 wafers, each with one of 8 defect patterns.
- **Input:** the `waferMap` column (values: `0` = no die, `1` = good die, `2` = defective die).
- **Labels:** the `failureType` column. Used only for evaluation and for the supervised CNN classifier (step 6), never for training the autoencoder.
- **Data split:** the `fold` column.
  - The autoencoder is trained **only on folds 1–4** (about 20,000 wafers).
  - **Fold 0 is never used for training**, not even without labels. It is the final test set of the whole project, and the autoencoder must not see it, otherwise the comparison with the classical models would not be fair.
  - After training, embeddings are generated for **all** wafers, including fold 0, using the trained encoder.

All columns are described in `tutorials/wafer_dataset_columns.md`.

### Step 1: Prepare the maps

Wafer maps have different sizes (from 15×15 up to about 212×204), while a neural network needs inputs of a fixed size.

- Resize every map to **64×64** using **nearest-neighbour interpolation**. This keeps the values exactly 0, 1 or 2. Smooth interpolation would create meaningless in-between values such as 1.4.
- Convert each map into **two binary channels**: a wafer mask (die present: 1, otherwise 0) and a defect mask (defective die: 1, otherwise 0). This is clearer for the network than the values 0/1/2, which would suggest a false order between "no die", "good die" and "defective die".

### Step 2: Build and train a convolutional autoencoder

- Framework: **Keras**.
- **Encoder:** a few convolutional blocks (convolution, activation, downsampling), followed by a dense layer that outputs the embedding (default size: 32).
- **Decoder:** the mirror image of the encoder, rebuilding a 64×64 map from the embedding.
- **Loss:** a reconstruction loss comparing the rebuilt map with the original, for example binary cross-entropy per cell.
- **Early stopping:** keep a small part of folds 1–4 (for example 10% of the lots) as validation data and stop training when the validation loss stops improving. This prevents overfitting.

Expected outputs:

- training and validation loss curves;
- a figure with pairs of original and reconstructed maps, at least one example per defect type.

### Step 3: Extract embeddings

Pass every wafer (all 25,411, including fold 0) through the trained encoder and save the result as a table with one row per wafer:

- `origIndex`, `fold`, `failureType`, followed by the embedding values `emb_01` … `emb_32`.

A CSV file of this size (about 25,000 × 35) is small enough to be shared in the repository.

### Step 4: Classification with embeddings

Repeat the 8-class defect classification task, changing only the input:

- the same classifiers and hyperparameter grids as the 8-class classification task;
- the same data split: folds 1–4 for training and tuning, fold 0 for the final test;
- the same metrics: macro-F1, recall for each class and the confusion matrix.

Because everything except the input is identical, any difference in the results comes from the representation alone. The results are reported side by side with the results obtained on the 61 hand-crafted features.

### Step 5: Clustering with embeddings

Repeat the defect pattern clustering task, again changing only the input:

- the same clustering algorithms and settings as the clustering task;
- evaluation with ARI and NMI against the true defect types;
- a t-SNE plot of both representations (hand-crafted features and embeddings), coloured by the true defect type.

This is the cleanest test of the representation: neither the autoencoder nor the clustering ever uses the labels. It also answers a practical question: could a fab group wafers automatically, without manual labelling?

Note: silhouette scores are not comparable between the two representations, because they are computed in different feature spaces. The comparison must rely on ARI and NMI.

### Step 6: Supervised CNN classifier

Take the trained encoder, add a final classification layer (softmax over the 8 defect types) and fine-tune the whole network on the labels of folds 1–4. Use class weights so that rare classes such as Near-full are not ignored.

This gives a standard deep learning classifier that learns directly from the maps. It is evaluated on fold 0 with the same metrics as before and compared with the best classical model.

### Summary of the comparisons

| Comparison     | Hand-crafted side                   | Deep learning side            | Metrics                    |
| -------------- | ----------------------------------- | ----------------------------- | -------------------------- |
| Classification | best classical model on 61 features | same model on embeddings      | macro-F1, per-class recall |
| Clustering     | clustering on 61 features           | same clustering on embeddings | ARI, NMI                   |
| End-to-end     | best classical model on 61 features | fine-tuned CNN classifier     | macro-F1, per-class recall |

### Bonus 1: Embedding size

Train the autoencoder with embeddings of size 8, 16, 32 and 64, and repeat steps 4 and 5 for each. A too short embedding loses information about the defect pattern; a too long one keeps noise. The result is a plot of reconstruction loss and downstream macro-F1 / ARI against the embedding size. It also serves as the hyperparameter study required for the deep learning part.

### Bonus 2: Anomaly detection

Compute the reconstruction error of every wafer. Wafers that the autoencoder rebuilds badly differ from the typical maps it learned. Show the wafers with the highest error and check which defect types they belong to. They may reveal unusual patterns or wrongly labelled wafers, which has a direct use in a fab as an automatic warning system.
