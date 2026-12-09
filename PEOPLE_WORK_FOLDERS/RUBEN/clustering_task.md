# Semiconductor Wafer Defect Clustering
Author: Rubén Rodríguez Conde

## Objective

The goal of this part of the project is to see if clustering algorithms can identify different wafer defect patterns without using their labels during training. I tested three algorithms: K-Means, Hierarchical Clustering and DBSCAN.

## Data preprocessing

The dataset contains 25,411 samples. I selected 61 features and divided the data using the existing folds. Folds 1 to 4 contain 20,569 training samples, and fold 0 contains 4,842 test samples.

I used StandardScaler to normalize the features. The scaler was fitted only on the training data.

## K-Means

I started with 8 clusters because there are 8 defect categories in the dataset. After that, I tested different values of K from 2 to 15.

K = 2 gave the highest Silhouette Score, but K = 10 gave the highest ARI (0.2337). I also used PCA to visualize the clusters and see how the different defect types were distributed.

## Hierarchical Clustering

I used Agglomerative Clustering with 8 clusters and Ward linkage. The results were quite similar to K-Means, but slightly worse in all three evaluation metrics.

## DBSCAN

First, I plotted the K-distance graph to get an idea of which epsilon values could work. Then I tested 27 combinations of epsilon and min_samples.

The configuration with the highest ARI was eps = 3.5 and min_samples = 10. However, around 81% of the samples ended up in the same cluster, and around 17% were classified as noise.

## Final model

After comparing the results, I decided to use K-Means with 10 clusters. I trained the model using folds 1 to 4 and tested it on fold 0.

The final results on the test set were:

- Silhouette Score: 0.1929
- ARI: 0.2253
- NMI: 0.3698

The results were similar to those obtained during training. However, some defect categories were still difficult to separate.

## Files

The code is divided into six notebooks, covering data preprocessing, the three clustering algorithms, model comparison and final evaluation.

The preprocessing.py file contains the common functions used to load and prepare the data in each notebook.

## Conclusion

K-Means gave the best overall results out of the three algorithms I tested. Some defect patterns were easier to identify than others, but there was still a lot of overlap between categories.

Although the labels were not used during training, they were used to compare and select the models.

For future experiments, it would be interesting to reduce the number of features before applying clustering and see if this improves the results.