# 🛡️ PulseShield Fraud Intelligence
## Advanced Credit Card Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-green.svg)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen.svg)

A comprehensive, end-to-end fraud detection system featuring synthetic transaction data generation, advanced feature engineering, machine learning classification, probability-based scoring, and an interactive web dashboard for real-time fraud analysis.

---

## 🎯 Problem Statement

Credit card fraud represents a significant financial risk with:
- **High velocity**: Fraudsters operate at scale across multiple channels
- **Class imbalance**: Fraud represents <20% of transactions, making detection challenging
- **Real-time constraints**: Detection must occur within milliseconds
- **Interpretability**: Decisions must be explainable to stakeholders and customers

Traditional binary classification approaches fail to capture the probabilistic risk landscape. This project implements a **probability-ranked decision system** that prioritizes transactions by fraud likelihood.

---

## ✨ Key Features

### 🔧 Core ML Pipeline
- **Synthetic Data Generation**: 9,000+ realistic transactions with fraud heuristics
- **Feature Engineering**: 20+ engineered features including velocity, risk scores, and behavioral signals
- **Imbalance Handling**: `class_weight="balanced_subsample"` for minority class focus
- **Model Training**: RandomForest (350 estimators, max_depth=14) with hyperparameter tuning
- **Probability Scoring**: Fraud probability with configurable decision thresholds
- **Model Persistence**: Joblib serialization for production deployment

### 📊 Interactive Dashboard (Streamlit)
- **Hero Dashboard**: Real-time KPI cards (Precision, Recall, F1, Threshold)
- **Visualizations**: 
  - Confusion matrix heatmap
  - Feature importance ranking
  - Class distribution pie chart
  - Fraud rate by transaction channel
- **Prediction Interface**: Interactive form to score transactions in real-time
- **Threshold Tuning**: Dynamic threshold slider to adjust sensitivity/specificity trade-off
- **Transaction History**: Recent transactions with risk annotations

### 🚀 REST API (FastAPI)
- `/predict` endpoint for batch and single transaction scoring
- JSON request/response format
- Production-ready with lazy model loading
- Endpoint documentation at `/docs` (Swagger UI)

### 📈 Evaluation & Metrics
- Precision, Recall, F1-Score
- Confusion Matrix with heatmap visualization
- Feature Importance analysis with top 10 contributors
- Classification reports and ROC considerations
- Threshold optimization for business constraints

---

## 🏗️ Architecture

```
Credit Card Fraud Detection System
├── Data Generation (Synthetic, 9,000 transactions)
├── Feature Engineering (20+ features)
├── Train/Test Split (80/20, stratified)
├── Model Pipeline
│   ├── Preprocessing (Imputation, OneHotEncoding)
│   ├── RandomForest Classifier
│   └── Probability Calibration
├── Evaluation & Artifacts
├── Streamlit Dashboard
└── FastAPI Scoring Service
```

---

## 📋 Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| **Language** | Python | 3.8+ |
| **ML Framework** | scikit-learn | 1.0+ |
| **Data Processing** | pandas, numpy | Latest |
| **Visualization** | matplotlib | Latest |
| **Web Framework (UI)** | Streamlit | 1.5+ |
| **Web Framework (API)** | FastAPI | Latest |
| **Serialization** | joblib | Latest |
| **Server (API)** | Uvicorn | Latest |

---

## 📂 Project Structure

```
.
├── main.py                      # End-to-end pipeline entrypoint
├── model.py                     # FraudDetectionModel, training, evaluation, inference
├── utils.py                     # Data generation, feature engineering, preprocessing
├── api.py                       # FastAPI scoring endpoints
├── streamlit_app.py             # Interactive Streamlit dashboard
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── artifacts/
    ├── fraud_detector.joblib    # Trained model (generated after run)
    ├── confusion_matrix.png     # Evaluation visualization
    ├── feature_importance.png   # Feature ranking plot
    └── screenshots/             # Dashboard screenshots
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)

### Installation

Clone or download the repository and install dependencies:

```bash
# Create and activate virtual environment (optional but recommended)
python -m venv .venv
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Complete Pipeline

Train the model and evaluate performance:

```bash
python main.py
```

**Output:**
- Model metrics (Precision, Recall, F1, Confusion Matrix)
- Feature importance rankings
- Sample transaction predictions with fraud probability
- Saved artifacts: `artifacts/fraud_detector.joblib`, `artifacts/confusion_matrix.png`, `artifacts/feature_importance.png`

### Launch the Interactive Dashboard

```bash
streamlit run streamlit_app.py --server.port 8501
```

Open browser: **http://localhost:8501**

Features:
- Real-time model metrics and KPI cards
- Interactive confusion matrix and feature importance plots
- Pie chart of fraud vs. non-fraud class distribution
- Bar chart of fraud rate by transaction channel
- Live transaction prediction form with threshold tuning

### Start the REST API Server

```bash
python -m uvicorn api:app --port 8000 --reload
```

API Documentation: **http://localhost:8000/docs**

**Example Request:**
```json
POST /predict
{
  "transactions": [
    {
      "amount": 150.00,
      "hour": 23,
      "is_foreign": true,
      "merchant_risk": 0.6,
      ...
    }
  ]
}
```

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Precision** | 0.3781 |
| **Recall** | 0.5051 |
| **F1-Score** | 0.4324 |
| **Accuracy** | 0.7667 |
| **Decision Threshold** | 0.35 |
| **Dataset Size** | 9,000 transactions |
| **Fraud Rate** | 17.62% |

**Confusion Matrix:**
```
              Predicted
              Normal  Fraud
Actual Normal [1525] [329]
       Fraud  [196]  [200]
```

---

## 🎯 How It Works

### Pipeline Steps

1. **Data Generation**: Create 9,000 synthetic transactions with realistic fraud patterns
2. **Feature Engineering**: Extract 20+ behavioral and statistical features
   - `log_amount`, `amount_to_avg_ratio`, `velocity_24h_per_hour`
   - `night_risk`, `rapid_repeat_flag`, `credit_utilization`
   - `distance_from_home_km`, `merchant_risk`, and more
3. **Data Splitting**: Stratified 80/20 train/test split
4. **Model Training**: RandomForest with balanced class weights
5. **Probability Calibration**: Output fraud probability [0, 1]
6. **Threshold Optimization**: Convert probability to binary decision
7. **Evaluation**: Compute metrics, generate visualizations, save artifacts
8. **Inference**: Score new transactions via model, API, or dashboard

### Decision Logic

```
Fraud Probability → Threshold (0.35) → Decision (ALLOW / FRAUD)
- P(Fraud) ≥ 0.35 → FRAUD ⛔
- P(Fraud) < 0.35  → ALLOW ✅
```

---

## 🎨 Screenshots

Generated screenshots are saved to `artifacts/screenshots/`:

- **landing.png**: Dashboard hero with KPI cards
- **pie.png**: Fraud vs. non-fraud distribution
- **bar.png**: Fraud rate by transaction channel
- **confusion.png**: Confusion matrix heatmap
- **prediction.png**: Interactive prediction form
- **analyze.png**: Transaction analysis interface
- **training.png**: Model training metrics

To capture screenshots:
```bash
python artifacts/capture_screenshots.py
```

---

## 🔧 Configuration

### Tunable Parameters

Edit in `main.py`:
```python
config = DatasetConfig(
    n_samples=9000,           # Number of synthetic transactions
    fraud_rate=0.15,          # Proportion of fraudulent transactions
    seed=42
)

model = FraudDetectionModel(threshold=0.35)  # Decision threshold
```

Edit in `model.py`:
```python
RandomForestClassifier(
    n_estimators=350,         # Number of trees
    max_depth=14,             # Tree depth
    min_samples_leaf=2,       # Minimum samples per leaf
    class_weight="balanced_subsample"  # Handle class imbalance
)
```

---

## ⚙️ API Endpoints

### Health Check
```
GET /
Response: { "status": "healthy" }
```

### Predict Fraud
```
POST /predict
Body: { "transactions": [...] }
Response: { "predictions": [...], "probabilities": [...] }
```

Swagger UI: http://localhost:8000/docs

---

## 📚 Feature Engineering

**Engineered Features (20+):**
- `log_amount`: Log transformation of transaction amount
- `amount_to_avg_ratio`: Transaction amount vs. customer average
- `velocity_24h_per_hour`: Transaction frequency per hour
- `rapid_repeat_flag`: Multiple transactions within minutes
- `night_risk`: Risk score for transactions during off-hours
- `credit_utilization`: Customer's credit usage percentage
- `merchant_risk`: Historical fraud rate of merchant
- `distance_from_home_km`: Geographic distance from registered address
- And 12+ more derived features

---

## 🧪 Testing & Validation

The pipeline includes:
- Synthetic data validation (realistic distribution)
- Feature normalization checks
- Train/test performance comparison
- Sample prediction walkthrough
- Model artifact verification

Run tests:
```bash
python main.py          # Full pipeline test
python -m pytest        # (Optional) Unit tests
```

---

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| ModuleNotFoundError | Run `pip install -r requirements.txt` in venv |
| Port already in use | Change `--server.port` in Streamlit or `--port` in Uvicorn |
| Model not found | Run `python main.py` first to generate `artifacts/fraud_detector.joblib` |
| Slow startup | First run may be slow due to data generation; subsequent runs are faster |

---

## 📝 License

This project is licensed under the **MIT License**. See LICENSE file for details.

**MIT License Summary:**
- ✅ Free to use, modify, and distribute
- ✅ Include original license and copyright notice
- ✅ No warranty provided
- ✅ Can be used in commercial projects

---

## 👨‍💼 Project Information

- **Developed**: IITD Machine Learning Project-2
- **Purpose**: Advanced fraud detection pipeline with ML best practices
- **Status**: Production-ready
- **Version**: 1.0.0

---

## 📧 Support & Contribution

For questions, issues, or improvements:
1. Review the code structure in `model.py`, `utils.py`, `main.py`
2. Check the Streamlit dashboard for visual debugging
3. Adjust threshold and parameters in `main.py` for experimentation

---

## 🙏 Acknowledgments

This project demonstrates industry-standard practices for:
- Real-time fraud detection systems
- Imbalanced classification handling
- Production ML pipelines
- End-to-end project architecture
