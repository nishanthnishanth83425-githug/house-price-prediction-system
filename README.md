# House Price Prediction System

An end-to-end machine-learning demo that estimates house prices from property features using **Linear Regression** and a **Streamlit** interface.

## Features
- Explore a tabular housing dataset with Pandas
- Train/test split and Linear Regression model
- Evaluation with MAE, RMSE, and R²
- Save and load the trained model with Joblib
- Predict a price through a Streamlit web app

## Project structure
```text
house-price-prediction-system/
├── data/house_prices.csv
├── train.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/       # created after training
└── results/      # created after training
```

## Setup
```bash
python -m venv .venv
```
Windows:
```bash
.venv\\Scripts\\activate
```
macOS/Linux:
```bash
source .venv/bin/activate
```
Install packages:
```bash
pip install -r requirements.txt
```

## Train the model
```bash
python train.py
```
This creates `models/house_price_model.joblib`, `results/metrics.json`, and `results/actual_vs_predicted.png`.

## Run the Streamlit app
```bash
streamlit run app.py
```

## Dataset note
The included CSV is a **synthetic demonstration dataset** generated for this educational project. It is not real property-market data and must not be used for real valuations. Replace it with a licensed, representative dataset for meaningful real-world modelling. The location score is a simplified numeric demo feature.

## GitHub upload
```bash
git init
git add .
git commit -m "Add house price prediction system"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/house-price-prediction-system.git
git push -u origin main
```

## LinkedIn post
I completed my Week 4 Machine Learning project: **House Price Prediction System**.

I built an end-to-end regression workflow using Python, Pandas, Scikit-learn, and Streamlit. The project includes data preparation, Linear Regression training, evaluation with MAE/RMSE/R², model saving, and an interactive prediction interface.

GitHub: [Add your repository link]

Note: The included dataset is synthetic and intended only for demonstration.

#Python #MachineLearning #LinearRegression #Streamlit #DataScience
