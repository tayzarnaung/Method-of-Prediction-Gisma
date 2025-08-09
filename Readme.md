# Credit Card Fraud Detection

This project implements a deep learning pipeline for detecting fraudulent credit card transactions using the `creditcard.csv` dataset. It is designed for the M507B Methods of Prediction module at GISMA University of Applied Sciences.

## Business Problem

With the rise of online transactions, credit card fraud has become a significant concern. The goal is to build a robust machine learning model that accurately identifies fraudulent transactions, reducing financial losses and improving customer trust. The dataset is highly imbalanced, making this a challenging classification problem.

## Approach

- **Exploratory Data Analysis (EDA):** Analyze the dataset for missing values, class imbalance, and feature distributions.
- **Data Preprocessing:** Scale numerical features and split the data into training and test sets.
- **Imbalanced Data Handling:** Use SMOTE (Synthetic Minority Over-sampling Technique) to balance the training data.
- **Model Architecture:** Build a deep neural network using Keras/TensorFlow with multiple dense and dropout layers.
- **Training:** Train the model on SMOTE-resampled data.
- **Evaluation:** Assess model performance using metrics suitable for imbalanced data (Precision, Recall, F1-score, Precision-Recall AUC).
- **Experimentation:** Compare pipeline variants to understand the impact of different design choices.

## Key Results

- **Precision:** Out of all predicted frauds, 62.22% were actual frauds.
- **Recall:** Out of all actual frauds, 85.71% were correctly identified.
- **F1-Score:** 0.7210 (harmonic mean of Precision and Recall).
- **Precision-Recall AUC:** 0.8554 (overall performance across thresholds).

## Files

- `Credit Card Fraud Detection.ipynb`: Main Jupyter notebook containing code, analysis, and results.
- `creditcard.csv`: Dataset used for training and evaluation.
- `M507B Methods of Prediction - GH1043111 - Credit Card Fraud Detection.html`: Exported notebook for submission/presentation.
- `Readme.md`: Project overview and instructions.

## How to Run

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download) and place `creditcard.csv` in the project directory.
2. Open `Credit Card Fraud Detection.ipynb` in Jupyter Notebook or VS Code.
3. Run all cells sequentially to reproduce the analysis and results.

## Requirements

- Python 3.10+
- pandas, numpy, matplotlib, seaborn
- scikit-learn
- imbalanced-learn
- tensorflow, keras

Install dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn tensorflow keras
```

## References

- [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download)

---

## License
This is created for part of educational purpose.

For questions or feedback, contact Tay Zar Naung (GH1043111), GISMA University of Applied Science.