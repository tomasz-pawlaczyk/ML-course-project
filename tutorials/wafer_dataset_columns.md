### WM-811K cleaned dataset: column reference

This document describes every column in the two cleaned wafer files:

- `LSWMD_labeled.pkl` â€“ 169,681 wafers, all 8 defect types plus normal wafers (`none`)
- `LSWMD_patterns.pkl` â€“ 25,411 wafers, only the 8 defect types

Both files have exactly the same columns. Each row is one wafer.

A wafer is a thin silicon disc on which many identical chips (dies) are produced. After production every die is tested electrically and marked as good or defective. The **wafer map** is a picture of these test results, and the location of the defective dies often forms a recognisable **pattern** that points to the cause of the problem in the factory.

---

### 1. Identification (4 columns)

Used only to identify and trace wafers. **Never used as model inputs.**

| Column       | Meaning                                                                                                                                                                            |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `origIndex`  | Row number of this wafer in the original `LSWMD.pkl` file. Lets us trace any wafer back to the raw data.                                                                           |
| `lotName`    | Name of the production lot, e.g. `lot1234`. A lot is a batch of up to 25 wafers processed together on the same machines at the same time, so wafers from one lot are very similar. |
| `waferIndex` | Position of the wafer within its lot (1â€“25).                                                                                                                                       |
| `mapHash`    | A short fingerprint of the wafer map. Two wafers with identical maps have identical hashes. It was used to find and remove duplicated wafers during cleaning.                      |

---

### 2. Labels (2 columns)

The answers the models try to predict.

| Column        | Meaning                                                                                                                                                               |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `failureType` | The defect pattern assigned by experts. One of 9 values: `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Scratch`, `Near-full`, or `none` (no pattern). |
| `isPattern`   | `True` if the wafer has any of the 8 defect patterns, `False` if it is `none`. This is the label for the binary task "defect pattern or not".                         |

What the 8 patterns look like:

| Pattern     | Description                                                       |
| ----------- | ----------------------------------------------------------------- |
| `Center`    | Defects concentrated in the middle of the wafer                   |
| `Donut`     | A ring of defects around the centre, with a less defective middle |
| `Edge-Ring` | A ring of defects along the outer edge                            |
| `Edge-Loc`  | Defects in one area at the edge                                   |
| `Loc`       | Defects in one area inside the wafer                              |
| `Random`    | Many defects spread over the whole wafer without a shape          |
| `Scratch`   | A thin line of defects, usually mechanical damage                 |
| `Near-full` | Almost all dies defective                                         |

---

### 3. Data split (1 column)

| Column | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fold` | Number 0â€“4 that assigns the wafer to one of 5 equal parts of the data. **Fold 0 is the final test set** and is used only once, at the very end. **Folds 1â€“4 are used for training and for choosing model settings** (cross-validation). All wafers from one lot are always in the same fold, so a model is always tested on lots it has never seen. Each defect type is spread as evenly as possible over the 5 folds. |

---

### 4. Raw wafer map (1 column)

| Column     | Meaning                                                                                                                                                                                                                                                              |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `waferMap` | The wafer map itself: a 2-D grid of numbers, one number per position. `0` = no die (area outside the round wafer), `1` = good die, `2` = defective die. Maps have different sizes, from 15Ă—15 to about 212Ă—204, because different products have different die sizes. |

Because the maps have different sizes, they cannot be used directly by classical machine learning models. All columns in groups 6â€“9 are numbers computed from this map that describe it in a fixed-length form.

---

### 5. Basic map properties (5 columns)

Simple facts about each map. Useful for understanding the data. **Not part of the standard feature set.**

| Column        | Meaning                                                                                                                |
| ------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `dieSize`     | Value from the original dataset. Despite its name it matches the number of dies on the wafer, not their physical size. |
| `mapHeight`   | Number of rows in the map.                                                                                             |
| `mapWidth`    | Number of columns in the map.                                                                                          |
| `nDefectDies` | Number of defective dies (cells equal to `2`).                                                                         |
| `defectRatio` | Share of defective dies among all dies, between 0 and 1. For example 0.15 means 15% of the dies failed.                |

---

### 6. Density features (13 columns): *where* the defects are

The map is divided into a 5Ă—5 grid that scales with the map size, so every wafer gets the same regions. From this grid 13 regions are taken: 4 strips along the edges and 9 blocks in the middle.

```
              dens_top
        â”Śâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
        â”‚  r1c1   r1c2   r1c3 â”‚
dens_   â”‚  r2c1   r2c2   r2c3 â”‚   dens_
left    â”‚  r3c1   r3c2   r3c3 â”‚   right
        â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
             dens_bottom
```

Each value is the **share of defective dies in that region**: defective dies divided by all dies in the region (empty area outside the wafer is not counted). Values are between 0 and 1.

| Columns                                              | Region                                                                                                                  |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `dens_top`, `dens_bottom`, `dens_left`, `dens_right` | The 4 edge strips, each one fifth of the map wide. The corners belong to two strips at once.                            |
| `dens_inner_r1c1` â€¦ `dens_inner_r3c3`                | The 9 inner blocks, named by row (`r1`â€“`r3`) and column (`c1`â€“`c3`). `dens_inner_r2c2` is the very centre of the wafer. |

Example: a `Center` wafer has a high `dens_inner_r2c2`; an `Edge-Ring` wafer has high values in the 4 edge strips and low values inside.

---

### 7. Radon features (40 columns): *shape* and *direction* of the defects

These features come from the **Radon transform**. The idea is similar to a CT scan: straight lines (rays) are passed through the wafer, and for every ray we count how many defective dies it crosses. This is done for many ray positions and for many angles (0Â° to 180Â°).

The ray position is described by a number from **01 to 20**:
`01` = a ray touching one edge of the wafer, `10`â€“`11` = a ray through the centre, `20` = a ray touching the opposite edge.

For each of the 20 positions the ray is rotated through all angles, giving many counts. Two numbers are kept:

| Columns                           | Meaning                                                                                                                                                                                                                                                                                                                       |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `radon_mean_01` â€¦ `radon_mean_20` | The **average** number of defects on a ray at this position. Shows *where* the defects lie: a peak in the middle positions means defects in the centre, peaks at both ends mean a ring at the edge.                                                                                                                           |
| `radon_std_01` â€¦ `radon_std_20`   | The **standard deviation** of the counts when the ray is rotated. Shows *whether the pattern has a direction*. A line (`Scratch`) gives many defects when the ray runs along it and almost none when it crosses it, so the value is high. Round shapes (`Center`, rings) look the same from every angle, so the value is low. |

Both profiles are divided by the size of the map, so wafers of different sizes are comparable.

---

### 8. Geometry features (6 columns): shape of the largest defect cluster

Defective dies that touch each other (side by side) are joined into clusters. Most patterns have one dominant cluster, while single scattered defects are treated as noise. The features describe the **largest** cluster.

| Column              | Meaning                                                                                                                                                                                                                                         |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `geom_area`         | Size of the cluster as a share of the whole map.                                                                                                                                                                                                |
| `geom_perimeter`    | Length of the cluster's border, divided by the map diagonal. A long, ragged border gives a high value.                                                                                                                                          |
| `geom_major_axis`   | Length of the cluster (its longest dimension), divided by the map diagonal.                                                                                                                                                                     |
| `geom_minor_axis`   | Width of the cluster (its shortest dimension), divided by the map diagonal.                                                                                                                                                                     |
| `geom_eccentricity` | How stretched the cluster is, between 0 and 1. A circle gives 0, a thin line gives almost 1. `Scratch` has the highest values.                                                                                                                  |
| `geom_solidity`     | How "filled" the cluster is: its area divided by the area inside a rubber band stretched around it (the convex hull). A solid blob gives about 1; a ring or curved arc gives a low value because the rubber band encloses a lot of empty space. |

Eccentricity is computed from an ellipse fitted to the cluster, where $a$ is half of the long axis and $b$ half of the short axis:

$$
e = \sqrt{1 - \frac{b^2}{a^2}}
$$

---

### 9. Extra features (2 columns)

Added on top of the standard feature set from the literature.

| Column                 | Meaning                                                                                                                                                                                                                                                                                           |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `extra_centroid_dist`  | Distance from the centre of the largest cluster to the centre of the wafer, divided by half of the map diagonal. 0 = cluster in the middle, about 0.7 = cluster at the edge of the wafer. Separates patterns with a similar shape but a different location, e.g. `Center` vs `Loc` vs `Edge-Loc`. |
| `extra_region_density` | Number of separate defect clusters divided by the number of dies. High for `Random` (many small clusters), very low for `Near-full` (everything merges into one cluster).                                                                                                                         |

---

### Feature sets used by the models

| Name          | Columns                                              | Count |
| ------------- | ---------------------------------------------------- | ----- |
| `FEATURES_59` | groups 6 + 7 + 8 (standard set from Wu et al., 2015) | 59    |
| `FEATURES_61` | `FEATURES_59` + group 9                              | 61    |

Both lists are defined in `code/data_preprocessing/wafer_features_extraction.py` and can be imported from there. Groups 1â€“5 are **not** model inputs.
