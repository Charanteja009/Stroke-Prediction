# 🧠 Stroke Risk Prediction System

A complete **end-to-end machine learning project** that predicts the **risk of stroke** based on patient health and lifestyle information.  
This project combines **data science, machine learning, and web deployment** into a single, production-ready application.

---

## 📌 Project Overview

Stroke is one of the leading causes of death and long-term disability worldwide.  
Early identification of high-risk individuals can significantly improve preventive care and medical outcomes.

This project builds a **machine learning–powered stroke risk prediction system** using patient demographic and clinical data.  
The trained model is deployed via a **Flask web application** that provides real-time predictions through a clean, user-friendly interface.

**Real-world relevance:**
- Supports early screening and risk assessment
- Demonstrates applied ML in healthcare
- Showcases full ML lifecycle + deployment skills

---

## 🎯 Objectives

- Perform **exploratory data analysis (EDA)** to understand stroke risk factors
- Handle **missing data and class imbalance**
- Build and evaluate multiple machine learning models
- Select an **interpretable and robust final model**
- Deploy the trained model as a **web application**
- Make predictions accessible to non-technical users

---

## 📊 Dataset Description

- **Source:** Kaggle – *Healthcare Stroke Dataset*
- **Format:** CSV
- **Rows:** ~5,100
- **Columns:** 12 (after dropping ID)

### 🔑 Key Features

| Feature | Description | Type |
|------|------------|------|
| age | Patient age | Numerical |
| gender | Gender of patient | Categorical |
| hypertension | Hypertension (0/1) | Binary |
| heart_disease | Heart disease (0/1) | Binary |
| ever_married | Marital status | Categorical |
| work_type | Employment type | Categorical |
| Residence_type | Urban/Rural | Categorical |
| avg_glucose_level | Avg glucose level | Numerical |
| bmi | Body Mass Index | Numerical |
| smoking_status | Smoking habits | Categorical |

### 🎯 Target Variable
- **stroke** → `1` = Stroke occurred, `0` = No stroke

---

## 🔄 Project Workflow

### 1️⃣ Data Collection
- Loaded healthcare stroke dataset from CSV

### 2️⃣ Data Cleaning & Preprocessing
- Dropped irrelevant `id` column
- Handled missing values using **SimpleImputer**
- Encoded categorical variables with **OneHotEncoder**
- Normalized numerical features using **PowerTransformer**
- Addressed class imbalance using **SMOTE**

### 3️⃣ Exploratory Data Analysis (EDA)
- Distribution analysis of age, glucose levels, BMI
- Stroke occurrence vs hypertension & heart disease
- Categorical feature comparisons

### 4️⃣ Feature Engineering
- Column-wise preprocessing using **ColumnTransformer**
- Unified preprocessing + modeling via **Pipeline**

### 5️⃣ Model Building
Models evaluated:
- Logistic Regression
- Decision Tree
- Random Forest
- **Linear Discriminant Analysis (LDA)** ✅ *(Final)*

### 6️⃣ Model Evaluation
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

---

## 📈 Exploratory Data Analysis (EDA)

### 🔍 Key Insights
- Stroke risk increases significantly with **age**
- Patients with **hypertension or heart disease** have higher stroke probability
- Elevated **glucose levels** correlate strongly with stroke occurrence
- Dataset is **highly imbalanced** → required resampling

### 📊 Visualizations Used
- Histograms
- Boxplots
- Count plots
- Correlation heatmaps

---

## 🤖 Modeling & Algorithms Used

### Models Tried
- Logistic Regression
- Random Forest
- Decision Tree
- **Linear Discriminant Analysis (LDA)**

### ✅ Why LDA?
- Strong performance on imbalanced data
- Interpretable decision boundaries
- Fast and stable in production
- Works well after dimensionality expansion via one-hot encoding

---

## 📏 Evaluation Metrics

| Metric | Purpose |
|-----|--------|
| Accuracy | Overall correctness |
| Precision | Reliability of positive predictions |
| Recall | Ability to detect actual stroke cases |
| F1-Score | Balance between precision & recall |
| ROC-AUC | Overall model discrimination power |

---

## 🧠 Results & Insights

- The final **LDA + SMOTE pipeline** achieved strong recall for stroke cases
- Model outputs **probability scores**, not just labels
- Designed to **prioritize patient safety** by minimizing false negatives

**Practical Impact:**
- Helps identify high-risk patients early
- Demonstrates real-world ML deployment
- Suitable for clinical decision-support prototypes

---

## ⚙️ Installation & Usage

---

### 📦 Install Dependencies
```bash
pip install -r requirements.txt
```
▶️ Run the Application
```bash
python app.py
```
### 🌐 Access the App
Open your browser and navigate to:
```bash
http://127.0.0.1:5000/
```

📁 Folder Structure
```bash
stroke-risk-prediction/
│
├── app.py                     # Flask application
├── training.py                # Model training pipeline
├── pipeline.pkl               # Saved ML pipeline
├── StrokePrediction.ipynb     # EDA & experimentation notebook
├── healthcare-dataset-stroke-data.csv
├── requirements.txt
│
├── templates/
│   ├── index.html             # Main UI
│   ├── index2.html            # UI iteration
│   └── index2_backup.html
│
└── README.md
```
## 🏁 Conclusion

This project successfully demonstrates an **end-to-end data science workflow**, covering everything from data exploration and preprocessing to model deployment in a real-world application.

### 🔑 Key Takeaways
- Performed in-depth **Exploratory Data Analysis (EDA)** to identify critical stroke risk factors  
- Effectively handled **missing values and class imbalance** using robust preprocessing techniques  
- Built and evaluated multiple machine learning models, selecting **Linear Discriminant Analysis (LDA)** for its interpretability and performance  
- Designed a **production-ready ML pipeline** combining preprocessing, SMOTE, and modeling  
- Deployed the model using **Flask**, making predictions accessible through a user-friendly web interface  

### 🌍 Real-World Impact
- Enables **early stroke risk assessment**, supporting preventive healthcare decisions  
- Demonstrates practical application of machine learning in the **healthcare domain**  
- Showcases skills relevant to **Data Science, Machine Learning, and Applied AI roles**

Overall, this project highlights strong foundations in **data analysis, machine learning, and deployment**, making it a solid and credible portfolio project for both recruiters and technical peers.
