**!! RULES !!**

- **Do not modify anything in `/code` or `/data`!!!** You can read and use the datasets, but do not change the data files.`/code` is reserved for the final, cleaned code that we hand in
- Work only in your own folder: `PEOPLE_WORK_FOLDERS/<YOUR_NAME>`.
- Push everything to the `main` branch. **Do not create your own branches!!!**
- Always run `git pull` before you start working and before you push, so you don't overwrite someone else's work.
- Use the shared data split for the wafer data: the `fold` column, where fold 0 is the final test set (used only once, at the end) and folds 1–4 are for training and tuning.

# Dataset 1 – Wafer yield

File: `data/semiconductor_yield_forecasting_data.csv` (1,250 wafers from 50 production lots)

### Iñigo – Yield prediction (regression)

Predict the yield of each wafer, meaning the fraction of working chips, from the manufacturing data: process parameters, tools used, inline measurements and electrical tests. Compare several regression models with different settings, choose the best one and explain which features matter most.

As an extra, find the earliest stage of production at which yield can already be predicted well: right after processing, after inline measurements, or just before the final test. This would let a fab spot low-yield wafers sooner.

Wafers from the same lot are very similar, so models must always be tested on lots they have not seen during training.

# Dataset 2 – Wafer maps (WM-811K)

Files:

- `data/WM-811k Wafermap/LSWMD_patterns.pkl` – 25,411 wafers with one of 8 defect patterns
- `data/WM-811k Wafermap/LSWMD_labeled.pkl` – 169,681 wafers: the 8 defect patterns plus normal wafers (`none`), shared separately

Both files are already cleaned and contain 61 ready-to-use features computed from each wafer map.

### Tomasz – Binary defect detection (classification)

Prepare the wafer data for the whole team: cleaning, removing duplicates, the shared data split and feature extraction from the wafer maps (done).

Then decide whether a wafer has any defect pattern at all or is a normal wafer. In a real fab most wafers are normal, so this is the first filter: only wafers flagged as defective go on to defect type recognition. The main challenge is that about 85% of the wafers are normal. Missing a defective wafer is worse than a false alarm, so finding as many defective wafers as possible is the priority.

Finally, combine this model with Adrian's best model into a two-step system (first "defect or not", then "which defect") and evaluate it as a whole.

### Adrian – Defect pattern classification (8 classes)

Recognise the type of defect pattern on a wafer: Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch or Near-full. Each pattern points to a different problem in the production line, so recognising it quickly helps engineers find the cause.

Compare several classification models with different settings and choose the best one. Show which defect types are easy to recognise and which get confused with each other, with special attention to the rare classes (Near-full has only about 140 wafers).

### Ruben – Defect pattern clustering

Group the defective wafers into clusters without using their labels, then check how well the clusters match the real defect types. This shows whether defect patterns form natural groups that a system could discover on its own, which matters because most wafer maps in a real fab are never labelled.

Compare several clustering methods and settings, and show which defect types separate easily and which mix together (for example Loc with Edge-Loc, or Center with Donut).

### Eneko – Deep learning: learned representations of wafer maps

Let a neural network learn its own description of each wafer map instead of using the features designed by people. An autoencoder compresses each map into a short vector (an embedding) and learns to rebuild the map from it. It needs no labels, so it can also learn from the many wafers that were never labelled.

Then use these embeddings for the same 8-class defect classification as Adrian and the same clustering as Eneko. This answers the main question of the deep learning part: do features learned by a network describe defects better than hand-crafted ones?
