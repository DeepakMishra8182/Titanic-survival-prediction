from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values safely
        pclass = int(request.form.get('Pclass', 1))
        sex = int(request.form.get('Sex', 0))
        age = float(request.form.get('Age', 25))
        sibsp = int(request.form.get('SibSp', 0))
        parch = int(request.form.get('Parch', 0))
        fare = float(request.form.get('Fare', 10))

        # ✅ VALIDATION (VERY IMPORTANT)
        if pclass < 1 or pclass > 3:
            return render_template('index.html', prediction_text="❌ Pclass must be between 1 and 3")

        if age < 0 or age > 100:
            return render_template('index.html', prediction_text="❌ Age must be between 0 and 100")

        if sibsp < 0 or parch < 0:
            return render_template('index.html', prediction_text="❌ Family values cannot be negative")

        if fare < 0:
            return render_template('index.html', prediction_text="❌ Fare cannot be negative")

        # Embarked encoding
        embarked = request.form.get('Embarked', 'S')
        embarked_Q = 1 if embarked == 'Q' else 0
        embarked_S = 1 if embarked == 'S' else 0

        # Feature Engineering
        family_size = sibsp + parch + 1
        is_alone = 1 if family_size == 1 else 0

        features = np.array([[pclass, sex, age, sibsp, parch, fare,
                              embarked_Q, embarked_S, family_size, is_alone]])

        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][prediction]

        # Result text
        if prediction == 1:
            result = f"🟢 Survived (Confidence: {probability*100:.2f}%)"
        else:
            result = f"🔴 Not Survived (Confidence: {probability*100:.2f}%)"

        return render_template('index.html', prediction_text=result)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error ❌: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)