# NetShield

### Network Intrusion Detection and Traffic Analysis System

NetShield is a mini machine learning project developed as a learning experiment to understand how machine learning techniques can be applied to network intrusion detection.

It uses a Random Forest classifier to analyze network traffic records and classify them as **Normal** or **Attack**, based on patterns learned from the UNSW-NB15 dataset.

## Features

- Network traffic classification (Normal / Attack)
- Random Forest-based prediction
- CSV file upload and analysis
- Prediction probabilities and confidence scores
- Interactive dashboard using Streamlit
- Model comparison and feature importance analysis

## Machine Learning Models

The project includes experiments with multiple classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

Random Forest is used as the primary model for network traffic classification.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Plotly

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/NetShield.git
cd NetShield
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the Dataset

Place the required UNSW-NB15 training and testing CSV files inside the `data/` directory.

### 6. Start the Application

```bash
streamlit run app.py
```
## Dataset

This project uses the UNSW-NB15 dataset for model training and evaluation. It contains network traffic records with features describing network connections and traffic behaviour.

Dataset source: [UNSW-NB15 Dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

## Learning Outcomes

This project helps in understanding:

- Data preprocessing and feature engineering for network traffic data.
- Binary classification using machine learning algorithms.
- Training and comparing classification models.
- Model evaluation using accuracy, precision, recall, F1-score and ROC-AUC.
- Feature importance and feature selection.
- Integrating a trained machine learning model into an interactive Streamlit application.

**Project Type:** Mini Machine Learning Project  
**Purpose:** Learning and experimentation
