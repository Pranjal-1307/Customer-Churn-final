# Customer Churn Prediction

A Machine Learning-based Customer Churn Prediction system that analyzes customer behavior and predicts whether a customer is likely to leave a company's service. The project includes data preprocessing, feature engineering, model training, evaluation, and an interactive Streamlit dashboard for real-time predictions and business insights.

---

## 📌 Features

* Predict customer churn using Machine Learning
* Compare multiple ML models
* Interactive Streamlit dashboard
* Data visualization and analytics
* Customer-wise churn prediction
* Model performance evaluation
* Business insights for customer retention

---

## 🛠️ Tech Stack

* **Language:** Python
* **Framework:** Streamlit
* **Libraries:**

  * Pandas
  * NumPy
  * Scikit-learn
  * XGBoost
  * Matplotlib
  * Seaborn
  * Joblib

---

## 📂 Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py                 # Streamlit application
│
├── data/
│   ├── raw/                   # Original datasets
│   └── processed/             # Cleaned datasets
│
├── models/
│   ├── logreg.pkl
│   ├── rf.pkl
│   ├── xgb.pkl
│   ├── preprocessor.pkl
│   ├── encoder.pkl
│   └── scaler.pkl
│
├── notebooks/
│
├── scripts/
│   ├── preprocess.py
│   ├── feature_selection.py
│   └── train_model.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 📊 Dataset

This project uses customer datasets containing demographic, account, and service information to predict customer churn.

Example features include:

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure
* Phone Service
* Internet Service
* Contract Type
* Payment Method
* Monthly Charges
* Total Charges
* Churn

---

## 🤖 Machine Learning Models

The following algorithms are implemented and compared:

* Logistic Regression
* Random Forest
* XGBoost

The best-performing model is saved and used by the Streamlit application for real-time predictions.

---

## 📈 Model Evaluation

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix

---

## 💻 Installation

Clone the repository:

```bash
git clone https://github.com/Pranjal-1307/customer-churn-prediction.git
```

Move into the project directory:

```bash
cd customer-churn-prediction
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

---

## 🚀 Dashboard Features

* Customer churn prediction
* Interactive input form
* Dataset exploration
* Data visualizations
* Model comparison
* Performance metrics
* Confusion Matrix
* ROC Curve
* Business insights

---

## 📷 Sample Workflow

1. Load customer dataset
2. Clean and preprocess data
3. Perform feature engineering
4. Train ML models
5. Evaluate model performance
6. Save the best model
7. Launch the Streamlit dashboard
8. Predict churn for new customers

---

## 🎯 Business Benefits

* Identify customers at risk of leaving
* Improve customer retention strategies
* Reduce revenue loss
* Enable data-driven decision-making
* Support targeted marketing campaigns
* Increase customer lifetime value

---

## 📦 Requirements

* Python 3.10+
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Matplotlib
* Seaborn
* Joblib

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## 👨‍💻 Author

**Pranjal Shah**

* GitHub: https://github.com/Pranjal-1307
* LinkedIn: https://www.linkedin.com/in/pranjal-shah-585810294/

---

## 📄 License

This project is licensed under the MIT License. Feel free to use, modify, and contribute.

---

## ⭐ Support

If you found this project useful, please consider giving it a **⭐ Star** on GitHub. Contributions, suggestions, and feedback are always welcome.
