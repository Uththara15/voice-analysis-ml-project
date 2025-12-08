# Voice Gender Recognition: Comparison of Classification Methods

This project applies various Machine Learning algorithms to classify voice samples as **Male** or **Female** based on acoustic properties. The goal is to compare the performance of different classifiers, analyze feature importance, and determine the most effective approach for voice gender recognition.

## Project Overview

Gender recognition by voice is a challenging pattern recognition problem. This project utilizes a dataset of acoustic features extracted from voice samples to train and evaluate supervised learning models.

The project covers the full Machine Learning pipeline:
1. **Data Preprocessing**: Cleaning, outlier detection, and scaling.
2. **Model Training**: Implementing six different classification algorithms.
3. **Feature Engineering**: Dimensionality reduction using PCA.
4. **Evaluation**: Comparing models based on Accuracy, F1-Score, and AUC-ROC.
5. **Visualization**: Analyzing feature distributions and decision boundaries.

## Dataset

The dataset used is the **Voice Gender Dataset** (commonly found on Kaggle/UCI Machine Learning Repository). It consists of **3,168 recorded voice samples** from male and female speakers.

* **Target Variable**: `label` (Male / Female)
* **Features**: 20 acoustic properties measured in Hz or related units (e.g., `meanfreq`, `sd`, `median`, `Q25`, `Q75`, `IQR`, `skew`, `kurt`, `sp.ent`, `sfm`, `mode`, `centroid`, `meanfun`, etc.).

## Methodology

### 1. Data Preprocessing
* **Label Encoding**: Converted string labels ('male', 'female') to binary integers.
* **Outlier Removal**: Applied Z-score filtering to remove rows with extreme outliers (Z > 3), resulting in a cleaner dataset of ~2,795 samples.
* **Scaling**: Applied `StandardScaler` to normalize feature distributions.
* **Split**: 80% Training set, 20% Test set.

### 2. Models Implemented
The following classifiers were trained and tuned:
* **Decision Tree**
* **Support Vector Machine (SVM)** - *Radial Basis Function (RBF) Kernel*
* **k-Nearest Neighbors (kNN)**
* **Gaussian Naive Bayes**
* **Random Forest**
* **PCA + Random Forest** (Dimensionality Reduction)
* **AdaBoost** (Boosting Ensemble)

## Results & Performance

All models were evaluated on the held-out test set. **Support Vector Machine (SVM)** achieved the highest performance across all metrics.

| Model | Accuracy | Precision | Recall | F1-Score | AUC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SVM** | **98.93%** | **0.9888** | **0.9888** | **0.9888** | **0.9993** |
| **AdaBoost** | 98.57% | 0.9896 | 0.9813 | 0.9854 | 0.9990 |
| **Random Forest** | 98.39% | 0.9850 | 0.9813 | 0.9832 | 0.9990 |
| **PCA + Random Forest** | 98.03% | 0.9813 | 0.9776 | 0.9794 | 0.9980 |
| **kNN** | 97.50% | 0.9704 | 0.9776 | 0.9740 | 0.9912 |
| **Decision Tree** | 96.78% | 0.9630 | 0.9701 | 0.9665 | 0.9679 |
| **Naive Bayes** | 91.23% | 0.8925 | 0.9291 | 0.9104 | 0.9591 |

### Key Findings
1.  **Feature Importance**: The **`meanfun`** (mean fundamental frequency) was identified as the single most critical predictor of gender across all tree-based models, followed by **`IQR`** (Interquartile Range).
2.  **SVM Dominance**: SVM effectively separated the classes with a near-perfect AUC, likely due to its ability to handle high-dimensional margins efficiently.
3.  **Naive Bayes**: Performed the poorest, suggesting that the features in this dataset are correlated, violating the algorithm's independence assumption.

## Visualizations

The notebook includes detailed visualizations:
* **Correlation Heatmaps** to understand feature relationships.
* **ROC Curves** comparing the True Positive vs. False Positive rates for all models.
* **Feature Importance Plots** highlighting the dominance of `meanfun`.
* **2D Decision Boundaries** visualizing how SVM separates Male/Female clusters using the top 2 features.

## How to Run

1.  Clone the repository:
    ```bash
    git clone [https://github.com/your-username/voice-gender-recognition.git](https://github.com/your-username/voice-gender-recognition.git)
    ```
2.  Install dependencies:
    ```bash
    pip install pandas numpy seaborn matplotlib scikit-learn
    ```
3.  Open the Jupyter Notebook:
    ```bash
    jupyter notebook assignment_topic_6_comp_voices.ipynb
    ```

## Future Improvements
* **Hyperparameter Tuning**: Implement GridSearchCV to fine-tune kNN (k-value) and SVM (C and Gamma parameters).
* **Deep Learning**: Experiment with Neural Networks (MLP) to see if they can surpass the 99% accuracy threshold.
* **Cross-Validation**: Implement K-Fold cross-validation to ensure model stability.

## Author
**Madee Uththara Deegoda Gamage**

---
*This project was completed as part of the Machine Learning Topic 6 Assignment.*