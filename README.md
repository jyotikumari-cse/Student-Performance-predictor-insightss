# Student Performance Predictor

An intelligent academic analytics and machine learning web application built with **Python**, **Scikit-learn**, **Plotly**, and **Streamlit**. The system predicts a student's estimated final examination marks from their attendance percentage, internal assessment marks, and previous examination scores while providing visual cohort analytics and evidence-based academic insights.

---

## Key Features

- **Calibrated Regression Pipeline**: Trains and compares four scikit-learn regression algorithms (`Linear Regression`, `Ridge Regression`, `Random Forest Regressor`, and `Gradient Boosting Regressor`) using `MAE`, `MSE`, `RMSE`, and `R² Score`, automatically selecting and persisting the best model with `Joblib`.
- **Interactive Predictor & Validation**: Validates input ranges (`0–100`), computes deterministic predictions, assigns standardized performance bands (`Distinction`, `First Class`, `Second Class`, `Pass`, `Needs Improvement`), and explains the score transparently.
- **Interactive Plotly Visualizations**: Explores relationships between attendance, internal marks, previous marks, and final examination outcomes with regression trendlines and active student markers.
- **Evidence-Grounded Academic Insights**: Highlights strengths and practical focus areas across attendance, internal assessments, and prior exam performance without making unsupported claims.
- **Session Prediction History & CSV Export**: Tracks all predictions made during the session and allows one-click CSV download.

---

## Project Structure

```text
Student-Performance-Predictor/
│
├── app.py
├── train_model.py
├── generate_dataset.py
├── requirements.txt
├── README.md
│
├── data/
│   └── student_performance.csv
│
├── models/
│   ├── best_model.pkl
│   └── model_metadata.json
│
├── assets/
│   └── style.css
│
└── utils/
    ├── __init__.py
    ├── preprocessing.py
    └── prediction.py
```

---

## Local Installation & Execution

1. **Clone the repository and navigate into the project directory:**
   ```bash
   cd Student-Performance-Predictor
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the dataset:**
   ```bash
   python generate_dataset.py
   ```

5. **Train and evaluate the machine learning models:**
   ```bash
   python train_model.py
   ```

6. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

---

## Deploying to Streamlit Community Cloud

1. Push the complete `Student-Performance-Predictor` folder to a public or private GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Click **Deploy** to receive your live public application URL. No API keys or paid external services are required.
