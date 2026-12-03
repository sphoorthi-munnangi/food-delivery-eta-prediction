
# Food Delivery ETA Prediction & Reliability Analysis

A machine learning project exploring food delivery time prediction, model performance, and prediction reliability under different operating conditions.

## Project Overview

Accurate delivery time estimates (ETAs) help food delivery platforms manage customer expectations and improve operational planning.

This project uses a synthetic dataset of 50,000 food delivery orders to investigate three questions:

1. Which regression model provides the most accurate delivery time predictions?
2. Which factors are most influential in predicting delivery duration?
3. How does prediction reliability vary across traffic conditions and delivery distances?

Beyond comparing model accuracy, the project investigates subgroup prediction errors, feature importance, and limitations of synthetic delivery data.

## Dataset

**Source:** [Food Delivery Time Prediction Dataset - Kaggle](https://www.kaggle.com/datasets/dharmendrapandit12/food-delivery-time-prediction-dataset)

- 50,000 synthetic delivery orders
- 24 original variables
- Target: `Time_taken_min`
- No missing values or duplicate records

The dataset includes information about road distance, traffic, weather, vehicle type, restaurant workload, and rider characteristics.

The notebook downloads the dataset automatically using KaggleHub. The raw dataset is not included in this repository.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- KaggleHub
- Google Colab
- Git and GitHub

## Machine Learning Approach

### Data Preparation

The dataset was divided into 40,000 training observations and 10,000 testing observations.

Categorical variables were one-hot encoded. Actual delivery speed and preparation time were excluded to reduce the risk of using information unavailable when an initial ETA is generated.

### Models Evaluated

Three regression approaches were implemented:

1. Linear Regression
2. Random Forest Regression
3. Histogram Gradient Boosting Regression

Model performance was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Five-fold cross-validation

## Model Performance

### Test-Set Results

| Model | MAE (min) | RMSE (min) | R² |
|---|---:|---:|---:|
| Linear Regression | 6.69 | 9.47 | 0.9294 |
| Random Forest | 4.16 | 5.47 | 0.9764 |
| **Histogram Gradient Boosting** | **3.38** | **4.40** | **0.9848** |

Histogram Gradient Boosting achieved the lowest prediction error, reducing MAE by approximately 18.8% compared with Random Forest.

### Five-Fold Cross-Validation

| Model | Mean MAE | MAE Std. Dev. |
|---|---:|---:|
| Histogram Gradient Boosting | 3.4034 | 0.0216 |
| Random Forest | 4.3037 | 0.0413 |
| Linear Regression | 6.5975 | 0.0600 |

Cross-validation was performed on the training portion of the synthetic dataset, with categorical encoding fitted separately within each fold.

## Key Findings

### 1. Prediction Errors Increase Under Severe Traffic

Although Histogram Gradient Boosting performed best overall, its prediction errors varied considerably across traffic conditions.

| Traffic Level | Random Forest MAE | Histogram GB MAE |
|---|---:|---:|
| Low | 3.76 | 3.11 |
| Moderate | 4.55 | 3.57 |
| High | 5.87 | 4.60 |
| Severe | 7.32 | 6.81 |

Histogram Gradient Boosting's prediction error under severe traffic was approximately 119% higher than under low traffic.

This illustrates why overall model accuracy should be supplemented with subgroup-level evaluation.

### 2. Road Distance Is Highly Influential

Permutation feature importance identified road distance as the most influential individual predictor for both Random Forest and Histogram Gradient Boosting.

Shuffling road distance increased Histogram Gradient Boosting's MAE by approximately 25.87 minutes in a sampled evaluation.

Traffic and vehicle-type indicators also contributed substantially to model performance.

Permutation importance measures model reliance, not causal effects.

### 3. The 180-Minute Ceiling Affects Model Behavior

The synthetic dataset contains an unusual concentration of deliveries recorded at exactly 180 minutes.

For these observations:

- Random Forest MAE: 1.91 minutes
- Histogram Gradient Boosting MAE: 6.41 minutes

Histogram Gradient Boosting produced predictions above 180 minutes for 107 of the 348 ceiling observations in the test set, while Random Forest produced none.

This suggests that the apparent synthetic-data boundary may influence comparisons between the models.

### 4. Synthetic Delivery Times Differ from Published Observations

The dataset's average delivery time was 83.87 minutes.

A published U.S. study by Intouch Insight and Technomic (2024) reported an average of 33.40 minutes across 600 observed food delivery orders.

These samples are not directly comparable by geography, route characteristics, or measurement definitions. The comparison is a plausibility check rather than a validation of predictive accuracy.

## Limitations

- The dataset is synthetic, so results may not generalize to actual food deliveries.
- Severe traffic was represented by only 97 observations in the test set.
- A possible 180-minute outcome ceiling may influence model behavior.
- The original test set was examined during model development, so it is not a completely untouched final evaluation.
- Some predictors may not be available at the moment an ETA is generated.
- Permutation importance was computed on sampled observations using individually encoded features.

## Future Improvements

- Evaluate models on real delivery transactions.
- Use time-based validation to approximate real-world deployment.
- Experiment with prediction intervals for uncertainty-aware ETAs.
- Investigate grouped permutation feature importance.
- Explore further hyperparameter tuning within cross-validation.

## Repository Structure

```text
food-delivery-eta-prediction/
├── notebooks/
│   └── food_delivery_analysis.ipynb
├── data/
├── visuals/
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

1. Open `notebooks/food_delivery_analysis.ipynb` in Google Colab.
2. Run the notebook cells in order.
3. The first cells install KaggleHub and download the dataset.
4. The remaining cells perform exploratory analysis, model training, cross-validation, and reliability evaluation.

The notebook requires access to the Kaggle dataset.

## Project Background and Contributions

This project originated as a collaborative assignment for DSBA 6156: Applied Machine Learning at UNC Charlotte, completed with Green Lee and Tanner Stroman.

This repository presents my individual implementation and subsequent extensions, including Histogram Gradient Boosting, five-fold cross-validation, comparative model reliability analysis, ceiling diagnostics, and model interpretability.

The original group project provided the initial research context. The portfolio version focuses on my technical work and additional analyses.

## References

- [Kaggle - Food Delivery Time Prediction Dataset](https://www.kaggle.com/datasets/dharmendrapandit12/food-delivery-time-prediction-dataset)
- [Intouch Insight & Technomic (2024) - The Path to 3rd Party Delivery Excellence](https://kioskindustry.org/wp-content/uploads/2024/09/The-Path-to-3rd-Party-Delivery-Excellence_-An-Intouch-Insight-Study-on-3rd-Party-Delivery-and-Technomic-Trends-Data-Cameron-Watt-Robert-Byrne.pdf)

