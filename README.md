# Heart Disease Inferential Analysis

This project explores inferential analysis and predictive modeling on the UCI Heart Disease dataset. It focuses on constructing a Bayesian Network and comparing a custom-built Mixed Naive Bayes classifier against standard library implementations.

## Overview

In many machine learning applications, standard models like `sklearn.naive_bayes.GaussianNB` apply a Gaussian Probability Density Function (PDF) across all features. However, real-world datasets often contain a mix of numerical (continuous) and categorical (discrete) features.

This project demonstrates a rigorous statistical approach by:
1. **Building a Mixed Naive Bayes Classifier from Scratch**: Handling numerical features with Gaussian PDFs and categorical features with Laplace-smoothed categorical likelihoods.
2. **Structuring Features via a Bayesian Network**: Mapping the logical flow of dependencies (e.g., Age & Sex -> Risk Factors -> Symptoms -> Target).
3. **Evaluating Performance**: Benchmarking the custom from-scratch model against `sklearn`'s GaussianNB.

## Results & Comparison

Our from-scratch Mixed Naive Bayes algorithm outperformed the standard scikit-learn implementation, proving that properly handling categorical distributions yields better real-world accuracy on this dataset.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| **From Scratch (Mixed NB)** | **0.8585** | **0.8495** | **0.8404** | **0.8449** |
| `sklearn.naive_bayes.GaussianNB` | 0.8195 | 0.8000 | 0.8085 | 0.8042 |

## Repository Structure

- `docs/`: Contains conceptual modeling documents, independence analysis, and presentation slides.
- `notebooks/`: Contains the original Jupyter Notebook (`INFERENTIAL_PROJECT.ipynb`) for detailed EDA and step-by-step execution.
- `src/`: 
  - `naive_bayes.py`: The custom `MixedNaiveBayesScratch` class.
  - `main.py`: The main execution script to run the comparison.

## How to Run

1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the main script to train the models and view the comparison:
   ```bash
   cd src
   python main.py
   ```
   *(The dataset `heart_disease.csv` will be automatically downloaded if not present).*
   
Alternatively, you can open and run `notebooks/INFERENTIAL_PROJECT.ipynb` using Jupyter.
