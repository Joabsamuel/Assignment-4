# Travel Insurance Purchase Prediction - Assignment 4

This project is my work for **Assignment 4**, where I built an end-to-end machine learning workflow on a small Travel Insurance dataset. The main objective is to clean messy data, create new features, compare two classification models, and predict whether a new customer will buy travel insurance.

---

## Project Overview

In this notebook (`Untitled6.ipynb`), I worked with a 5-row customer dataset containing details like **Age**, **Annual Income (in Lakhs)**, **Family Members**, **Frequent Flyer status**, and **Abroad Travel history**. Since real-world data often has errors, I included a missing value and an extreme outlier in the dataset to practice fixing them before training the models.

---

## What I Did & Learned

Through this assignment, I practiced the complete step-by-step data science pipeline:

### 1. Data Cleaning & Preprocessing
* **Handling Missing Values:** Replaced a missing value (`None`) in `Annual_Income` using the median (`fillna()`) so outliers wouldn't skew the replacement value.
* **Outlier Capping:** Fixed an extreme income outlier (`95.0 Lakhs`) by capping values above `25.0 Lakhs` using `np.where()`.
* **Encoding Categorical Data:** Converted `"Yes"` and `"No"` text columns (`Frequent_Flyer` and `Travelled_Abroad`) into binary numbers (`1` and `0`) so machine learning algorithms can read them.

### 2. Feature Engineering
* Created **`Income_Per_Member`** by dividing `Annual_Income` by `Family_Members` to understand individual financial capacity.
* Created **`Travel_Score`** by adding `Frequent_Flyer` and `Travelled_Abroad` together to measure overall travel activity.

### 3. Exploratory Data Analysis (EDA) & Visualization
* Used `groupby()` to compare the average annual income between customers who bought insurance and those who didn't.
* Built 3 charts using `matplotlib` and `seaborn`:
  1. **Count Plot:** Comparing abroad travel history against insurance purchases.
  2. **Horizontal Bar Chart:** Checking which features the Random Forest model found most important.
  3. **Correlation Heatmap:** Visualizing how strongly different features relate to each other.

### 4. Model Building & Evaluation
* Split the dataset into training (60%) and testing (40%) sets using `train_test_split` with `stratify=y`.
* Trained and compared two classification algorithms:
  * **Logistic Regression**
  * **Random Forest Classifier** (`n_estimators=10`)
* Evaluated both models using **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
* Tested the trained Random Forest model on a new customer profile (`Age: 40`, `Income: 15 Lakhs`, `Family: 3`, `Frequent Flyer: Yes`, `Travelled Abroad: Yes`) to predict their purchase decision.

---

## Tools & Libraries Used

* **Python**
* **Pandas & NumPy** – Data manipulation, cleaning, and feature creation
* **Scikit-Learn** – Train-test split, Logistic Regression, Random Forest, and evaluation metrics
* **Matplotlib & Seaborn** – Data visualization and heatmaps
* **Google Colab / Jupyter Notebook** – Coding environment

---

## Files in This Repository

* `Untitled6.ipynb` – Contains all the Python code, outputs, model comparison table, and charts.
* `README.md` – Documentation explaining the project workflow.

---

## How to Run

1. Open `Untitled6.ipynb` directly in **Google Colab** using the badge at the top of the notebook, or clone the repository locally:
   ```bash
