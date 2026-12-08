"""Flask interface for the trained crop recommendation model."""
from pathlib import Path
import os
import json
import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "crop_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

app = Flask(__name__)
# Configure SECRET_KEY in Vercel Environment Variables for persistent production sessions.
app.secret_key = os.environ.get("SECRET_KEY", "agriguide-demo-local-secret-change-in-production")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FIELDS = [
    ("N", "Nitrogen (N)", "Soil nitrogen content"),
    ("P", "Phosphorus (P)", "Soil phosphorus content"),
    ("K", "Potassium (K)", "Soil potassium content"),
    ("temperature", "Temperature (°C)", "Environmental temperature"),
    ("humidity", "Humidity (%)", "Relative humidity"),
    ("ph", "Soil pH", "Soil acidity / alkalinity"),
    ("rainfall", "Rainfall (mm)", "Amount of rainfall")
]
RANGES = {
    "N": (0, 300), "P": (0, 300), "K": (0, 300),
    "temperature": (-10, 60), "humidity": (0, 100),
    "ph": (0, 14), "rainfall": (0, 5000)
}

model = None
metadata = {}
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
if METADATA_PATH.exists():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))



@app.route("/style.css")
def stylesheet():
    # Vercel serves /public/style.css as /style.css; this route keeps local Flask working.
    return send_from_directory(BASE_DIR / "public", "style.css")

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        # Demo-only access: any non-empty username and password are accepted.
        # No account is created and no password is stored.
        if username and password:
            session["user"] = username
            return redirect(url_for("index"))
        error = "Enter a username and password to continue."
    return render_template("login.html", error=error)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
def index():
    if not session.get("user"):
        return redirect(url_for("login"))

    prediction = None
    top_crops = []
    error = None
    values = {key: "" for key in FEATURES}

    if request.method == "POST":
        if model is None:
            error = "The trained model was not found. Run python train_model.py first."
        else:
            try:
                parsed = []
                for key in FEATURES:
                    raw = request.form.get(key, "").strip()
                    values[key] = raw
                    if raw == "":
                        raise ValueError(f"Please enter a value for {key}.")
                    value = float(raw)
                    low, high = RANGES[key]
                    if not np.isfinite(value) or not low <= value <= high:
                        raise ValueError(f"{key} must be between {low} and {high}.")
                    parsed.append(value)

                row = np.array(parsed, dtype=float).reshape(1, -1)
                prediction = str(model.predict(row)[0])

                # These are model class scores, not calibrated real-world probabilities.
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(row)[0]
                    classes = model.classes_
                    order = np.argsort(scores)[::-1][:3]
                    top_crops = [
                        {"name": str(classes[i]), "score": round(float(scores[i]) * 100, 1)}
                        for i in order
                    ]
            except ValueError as exc:
                error = str(exc)
            except Exception:
                error = "The prediction could not be completed. Check the input values and model files."

    return render_template(
        "index.html", fields=FIELDS, values=values,
        prediction=prediction, top_crops=top_crops,
        error=error, model_name=metadata.get("selected_model", "Not trained"),
        username=session.get("user", "Farmer")
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
