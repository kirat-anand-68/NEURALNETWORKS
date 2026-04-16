from flask import Flask, request, jsonify
import pandas as pd
import joblib

# Initialize app
app = Flask(__name__)

# Load model and columns
model = joblib.load("final_model.pkl")
columns = joblib.load("col_names.pkl")

# Home route (just to check API is running)
@app.route('/')
def home():
    return "🚀 ML API is running!"

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json()

        # Extract values
        tv = data['TV']
        radio = data['radio']
        newspaper = data['newspaper']

        # Convert to DataFrame
        input_data = pd.DataFrame([[tv, radio, newspaper]], columns=columns)

        # Prediction
        prediction = model.predict(input_data)[0]

        return jsonify({
            "prediction": float(prediction)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# Run app
if __name__ == '__main__':
    app.run(debug=True)