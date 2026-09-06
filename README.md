# Student Academic Performance Tracking — Evaluation 1

## Problem Statement
Predict a student's academic performance (Poor / Average / Good) based on lifestyle
and academic habits, using machine learning. This stage covers data understanding,
exploratory data analysis, and initial cleaning.

## Dataset
- **File:** `final_unclean_student_dataset.csv`
- **Size:** 15,750 rows × 29 columns (raw, unclean)
- **Target column:** `Performance` (Poor / Average / Good)
- **Feature types:**
  - Numeric: StudyHours, Attendance, Assignments, SleepHours, PreviousSGPA, ScreenTime, etc.
  - Categorical: InternetAccess, TestPrep, ParentalEducation, StressLevel, MotivationLevel, etc.
- The dataset intentionally contains missing values, inconsistent formatting
  (e.g. Attendance stored with a trailing `%`), and duplicate rows to simulate
  real-world messy data.

## What's Been Done So Far
- Loaded and inspected the raw dataset (`head()`, `info()`, `shape`)
- Checked for missing values (`isnull().sum()`) and duplicate rows (`duplicated().sum()`)
- Performed exploratory data analysis: distribution plots for study hours,
  attendance, SGPA, screen time; class balance check for the target variable;
  relationship plots (test prep vs performance, parental education vs performance);
  missing-value heatmap and correlation heatmap
- Cleaned the data: removed 750 duplicate rows (15,750 → 15,000) and dropped the
  non-predictive `StudentID` column

## What's Been Added (Evaluation 2)
- Fixed the `Attendance` column (stripped trailing `%`, converted to numeric)
- Split data into features (`X`) and target (`y`), then into train/test sets (80/20, stratified)
- Built a preprocessing pipeline: mean imputation + scaling for numeric columns,
  most-frequent imputation + one-hot encoding for categorical columns
- Trained and compared 4 models: Logistic Regression, Decision Tree,
  Random Forest, and KNN — printed accuracy for each
- Evaluated the best model with a confusion matrix and classification report
- Saved the best model, preprocessor, and label encoder as `model.pkl`,
  `preprocessor.pkl`, `label_encoder.pkl`
- Added a demo cell that predicts on a sample of test students and compares
  actual vs. predicted performance

## What's Planned Next
- Build a Streamlit (or similar) app for live predictions using the saved
  model/preprocessor/encoder
- Hyperparameter tuning and cross-validation for a more robust comparison

## Files
- `final_unclean_student_dataset.csv` — raw dataset
- `EDA_and_Cleaning.ipynb` — data loading, EDA, cleaning, preprocessing,
  model training/evaluation, and a sample-prediction demo
- `requirements.txt` — Python dependencies
- `model.pkl`, `preprocessor.pkl`, `label_encoder.pkl` — generated after
  running the notebook end-to-end (best model + preprocessing objects)
