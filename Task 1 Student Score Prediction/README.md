# Task 1 - Student Score Prediction

## Overview

This project builds a Machine Learning model to predict students' exam scores based on their study hours.

The project is part of the Machine Learning Internship Tasks.

## Dataset

The dataset used in this project is the **Student Performance Factors** dataset.

- Number of samples: 6,607
- Number of features: 19 input features + 1 target
- Target variable: `Exam_Score`

## Objective

The main objective is to predict a student's exam score using their study hours.

## Workflow

The project follows these steps:

1. Load the dataset using Pandas.
2. Explore the dataset and understand its structure.
3. Check for missing values and duplicate rows.
4. Perform basic data analysis and visualization.
5. Analyze the relationship between study hours and exam scores.
6. Split the data into training and testing sets.
7. Train a Linear Regression model.
8. Generate predictions on the test set.
9. Evaluate the model using:
   - MAE
   - MSE
   - RMSE
   - R² Score
10. Save the trained model for future use.

## Model

The main model used is:

**Linear Regression**

The model was trained using:

- Feature: `Hours_Studied`
- Target: `Exam_Score`
- Training samples: 5,285
- Testing samples: 1,322

## Results

The model achieved the following results on the test set:

| Metric | Value |
|---|---:|
| MAE | 2.4476 |
| MSE | 10.8559 |
| RMSE | 3.2948 |
| R² | 0.2320 |

### Interpretation

The model's RMSE is approximately **3.29 points**, meaning that the predictions differ from the actual exam scores by around 3.29 points on average in terms of the RMSE measure.

The R² score of **0.232** indicates that using `Hours_Studied` alone explains about **23.2% of the variation** in exam scores.

This suggests that study hours have a meaningful relationship with exam performance, but other factors in the dataset also contribute to students' exam scores.

## Project Structure

```text
Task 1 Student Score Prediction/
│
├── data/
│   └── StudentPerformanceFactors.csv
│
├── notebooks/
│   └── student_score_prediction.ipynb
│
├── outputs/
│   ├── student_score_model.pkl
│   └── model_results.csv
│
└── README.md