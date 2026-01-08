from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load ML models
model = pickle.load(open("model.pkl", "rb"))          # Regression
risk_model = pickle.load(open("risk_model.pkl", "rb")) # Classification

# Ensure CSV exists
os.makedirs("data", exist_ok=True)
csv_path = "data/transactions.csv"
if not os.path.exists(csv_path):
    df = pd.DataFrame(columns=[
        'amount','txn_type','hour','location_distance',
        'device_change','failed_attempts','international','fraud'
    ])
    df.to_csv(csv_path, index=False)

@app.route('/')
def index():
    df = pd.read_csv(csv_path)
    
    # ✅ Convert fraud column to int to avoid dashboard issues
    if 'fraud' in df.columns:
        df['fraud'] = df['fraud'].astype(int)
    else:
        df['fraud'] = 0

    total = len(df)
    fraud = len(df[df['fraud']==1])
    safe = total - fraud
    risk = round(fraud / total * 100, 2) if total>0 else 0
    return render_template('index.html', total=total, fraud=fraud, safe=safe, risk=risk)

@app.route('/predict', methods=['POST'])
def predict():
    # Collect form data
    data = {
        'amount': float(request.form['amount']),
        'txn_type': int(request.form['txn_type']),
        'hour': int(request.form['hour']),
        'location_distance': float(request.form['location_distance']),
        'device_change': int(request.form['device_change']),
        'failed_attempts': int(request.form['failed_attempts']),
        'international': int(request.form['international'])
    }

    df_new = pd.DataFrame([data])

    # ✅ ML Predictions
    risk = int(risk_model.predict(df_new)[0])  # Classification (0 or 1)
    score = float(model.predict(df_new)[0])    # Regression score

    # ✅ Ensure fraud is stored as int
    df_new['fraud'] = int(risk)

    # Explainable AI
    explanation = []
    if data['amount'] > 50000: explanation.append("High Amount")
    if data['device_change']==1: explanation.append("New Device")
    if data['hour']<6 or data['hour']>22: explanation.append("Late Night Transaction")
    if data['international']==1: explanation.append("International Transaction")
    if data['failed_attempts']>=3: explanation.append("Multiple Failed Logins")

    # Save new transaction to CSV
    df_new.to_csv(csv_path, mode='a', header=False, index=False)

    return render_template('result.html', risk=risk, score=score, explanation=explanation)

if __name__=="__main__":
    app.run(debug=True)
