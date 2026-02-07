from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from flask_cors import CORS
from pymongo import MongoClient
import joblib, pandas as pd
import requests
import os
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)
app.secret_key = "earthscape_secret"
CORS(app)

# -------------------------
# MongoDB Setup
# -------------------------
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME")
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
users_col = db["users"]
feedback_col = db["feedback"]
data_col = db["climate_data"]

# -------------------------
# Initialize demo users if not exist
# -------------------------
if users_col.count_documents({}) == 0:
    users_col.insert_one({"username":"admin","password":"admin123","role":"admin"})

# -------------------------
# Load ML model
# -------------------------
model = joblib.load("climate_temp_model.pkl")
poly = joblib.load("poly_transformer.pkl")

# Load climate data into Mongo if empty
if data_col.count_documents({}) == 0:
    df = pd.read_csv("processed_gcag_data.csv")
    data_col.insert_many(df.to_dict(orient="records"))

# -------------------------
# Login / Logout
# -------------------------
@app.route("/", methods=["GET","POST"])
def login():
    if request.method=="POST":
        username = request.form["username"]
        password = request.form["password"]
        user = users_col.find_one({"username":username,"password":password})
        if user:
            session["username"] = username
            session["role"] = user["role"]
            if user["role"]=="admin":
                return redirect(url_for("admin_panel"))
            else:
                return redirect(url_for("analyst_panel"))
        return render_template("login.html", error="Invalid credentials")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# -------------------------
# Analyst Signup
# -------------------------
@app.route("/signup", methods=["POST"])
def signup():
    username = request.form["username"]
    password = request.form["password"]
    if users_col.find_one({"username":username}):
        return "<script>alert('User already exists!');window.location='/'</script>"
    users_col.insert_one({"username":username,"password":password,"role":"analyst"})
    session["username"] = username
    session["role"] = "analyst"
    return redirect(url_for("analyst_panel"))

# -------------------------
# Admin Panel
# -------------------------
# @app.route("/admin")
# def admin_panel():
#     if "role" not in session or session["role"]!="admin":
#         return redirect(url_for("login"))
#     feedbacks = list(feedback_col.find({}))
#     return render_template("admin.html", username=session["username"], feedbacks=feedbacks)
@app.route("/admin")
def admin_panel():
    if "role" not in session or session["role"] != "admin":
        return redirect(url_for("login"))

    # Fetch feedbacks
    feedbacks = list(feedback_col.find({}))

    # Fetch users to count analysts (excluding admin)
    users = list(users_col.find({}))
    total_analysts = sum(1 for u in users if u.get("role") == "analyst")

    return render_template(
        "admin.html",
        username=session["username"],
        feedbacks=feedbacks,
        total_analysts=total_analysts
    )


# -------------------------
# Analyst Panel
# -------------------------
@app.route("/analyst")
def analyst_panel():
    if "role" not in session or session["role"]!="analyst":
        return redirect(url_for("login"))
    return render_template("analyst.html", username=session["username"])

# -------------------------
# Upload Dataset
# -------------------------
@app.route("/upload_data", methods=["POST"])
def upload_data():
    if "role" not in session or session["role"]!="admin":
        return redirect(url_for("login"))
    if "file" not in request.files:
        return "<script>alert('No file selected');window.location='/admin'</script>"
    df = pd.read_csv(request.files["file"])
    data_col.delete_many({})
    data_col.insert_many(df.to_dict(orient="records"))
    return "<script>alert('Dataset uploaded successfully');window.location='/admin'</script>"

# -------------------------
# Retrain Model (dummy)
# -------------------------
@app.route("/retrain", methods=["POST"])
def retrain():
    if "role" not in session or session["role"]!="admin":
        return redirect(url_for("login"))
    return "<script>alert('Model retraining triggered!');window.location='/admin'</script>"

# -------------------------
# Historical Data API
# -------------------------
@app.route("/history", methods=["GET"])
def get_history():
    if "role" not in session:
        return jsonify({"error":"Login required"}),401
    data = list(data_col.find({}, {"_id":0}))
    return jsonify(data)

# -------------------------
# Predict Single Year
# -------------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "username" not in session:
        return jsonify({"error":"Login required"}),401
    year = request.get_json().get("year")
    year_poly = poly.transform([[year]])
    pred = model.predict(year_poly)[0]
    if pred>=1.5:
        risk="HIGH"
        risk_desc="Severe climate impacts expected"
    elif pred>=1.0:
        risk="MEDIUM"
        risk_desc="Moderate climate impacts expected"
    else:
        risk="LOW"
        risk_desc="Low climate impact expected"
    return jsonify({"year":year,"predicted_anomaly":round(float(pred),3),
                    "risk_level":risk,"risk_description":risk_desc})

# -------------------------
# Predict Multiple Years for Graph
# -------------------------
@app.route("/predict_multiple", methods=["POST"])
def predict_multiple():
    years = request.get_json().get("years", [])
    preds = []
    for y in years:
        y_poly = poly.transform([[y]])
        pred = model.predict(y_poly)[0]
        preds.append({"year":y,"predicted_anomaly":round(float(pred),3)})
    return jsonify(preds)

# -------------------------
# Feedback Submission
# -------------------------
@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No JSON received"}), 400

    username = data.get("username")
    message = data.get("message")

    if username and message:
        feedback_col.insert_one({
            "username": username,
            "message": message
        })
        print(f"Saved feedback from {username}: {message}")  # optional for debug
        return jsonify({"success": True})
    
    return jsonify({"success": False, "error": "Missing username or message"}), 400



WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")  # env variable
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

def get_current_weather(city="Karachi"):
    params = {
        "q": city,
        "appid": WEATHER_API_KEY,
        "units": "metric"
    }
    r = requests.get(BASE_URL, params=params)
    data = r.json()

    return {
        "temperature": data["main"]["temp"],
        "humidity": data["main"]["humidity"],
        "pressure": data["main"]["pressure"],
        "wind_speed": data["wind"]["speed"]
    }

@app.route("/current_weather")
def current_weather():
    city = request.args.get("city", "Karachi")  # default city
    weather = get_current_weather(city)
    if weather.get("error"):
        return jsonify(weather), 500
    return jsonify(weather)


# -------------------------
# Run App
# -------------------------
if __name__=="__main__":
    app.run(debug=True)
