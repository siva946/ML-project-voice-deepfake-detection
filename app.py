from flask import Flask, render_template, request, redirect, url_for, flash, session
import os
import numpy as np
import librosa
import joblib
from werkzeug.utils import secure_filename
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve
import seaborn as sns

app = Flask(__name__)
app.secret_key = "secret123"

MODEL_PATH = "audio_deepfake_model.pkl"
METRICS_PATH = "model_metrics.pkl"
try:
    model = joblib.load(MODEL_PATH)
    metrics = joblib.load(METRICS_PATH) if os.path.exists(METRICS_PATH) else None
except Exception as e:
    model = None
    metrics = None
    print(f"⚠️ Could not load model: {e}")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg"}

users = {}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        uname = request.form["username"].strip()
        pwd = request.form["password"].strip()

        if not uname or not pwd:
            flash("⚠️ Username and Password required!", "error")
            return redirect(url_for("register"))

        if uname in users:
            flash("⚠️ User already exists!", "error")
        else:
            users[uname] = {"password": pwd}
            flash("✅ Registered successfully! Please login.", "success")
            return redirect(url_for("login"))

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        uname = request.form["username"].strip()
        pwd = request.form["password"].strip()
        
        if uname in users and users[uname]["password"] == pwd:
            session["username"] = uname
            flash("✅ Logged in successfully!", "success")
            return redirect(url_for("upload"))
        else:
            flash("❌ Invalid Username or Password!", "error")
            return redirect(url_for("login"))

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("username", None)
    flash("✅ Logged out successfully!", "success")
    return redirect(url_for("home"))

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if "username" not in session:
        flash("⚠️ Please login first.", "error")
        return redirect(url_for("login"))

    if request.method == "POST":
        if "file" not in request.files:
            flash("❌ No file part!", "error")
            return redirect(request.url)

        file = request.files["file"]

        if file.filename == "":
            flash("❌ No selected file!", "error")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("❌ Only audio files are allowed (.wav, .mp3, .flac, .ogg)", "error")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        try:
            if model is None:
                flash("⚠️ Model not loaded. Please check your model file.", "error")
                return redirect(request.url)

            y, sr = librosa.load(file_path, sr=None)
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            mfccs_mean = np.mean(mfccs.T, axis=0).reshape(1, -1)

            prediction = model.predict(mfccs_mean)[0]
            prob = model.predict_proba(mfccs_mean)[0]

            label = "✅ Genuine Voice" if prediction == 0 else "❌ DeepFake Voice"
            confidence = f"{max(prob) * 100:.2f}%"
            result = f"{label} (Confidence: {confidence})"

            session["prediction_result"] = result
            session["prediction"] = int(prediction)
            session["confidence"] = float(max(prob))
            session["probabilities"] = prob.tolist()
            session["filename"] = filename
            
            flash("✅ File uploaded successfully!", "success")
            return redirect(url_for("accuracy"))

        except Exception as e:
            flash(f"❌ Error processing file: {str(e)}", "error")
            return redirect(request.url)

    return render_template("upload.html")

@app.route("/accuracy")
def accuracy():
    if "username" not in session:
        flash("⚠️ Please login first.", "error")
        return redirect(url_for("login"))
    
    if "prediction" not in session:
        flash("⚠️ No prediction data available.", "error")
        return redirect(url_for("upload"))
    
    generate_prediction_plots()
    return render_template("accuracy.html")

def generate_prediction_plots():
    plots_dir = os.path.join("static", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    pred = session.get('prediction', 0)
    conf = session.get('confidence', 0)
    probs = session.get('probabilities', [0.5, 0.5])
    
    # Prediction Confidence
    plt.figure(figsize=(8, 6))
    plt.bar(['Real', 'Fake'], probs, color=['#667eea', '#764ba2'], alpha=0.7, edgecolor='black', linewidth=2)
    plt.ylabel('Probability', fontsize=12, fontweight='bold')
    plt.title('Prediction Confidence', fontsize=14, fontweight='bold')
    plt.ylim(0, 1)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "accuracy.png"), dpi=100, bbox_inches='tight')
    plt.close()
    
    # Confusion Matrix (Prediction)
    plt.figure(figsize=(8, 6))
    cm = np.array([[1, 0], [0, 0]]) if pred == 0 else np.array([[0, 0], [0, 1]])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted', fontsize=12, fontweight='bold')
    plt.ylabel('Actual', fontsize=12, fontweight='bold')
    plt.title('Prediction Result', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"), dpi=100, bbox_inches='tight')
    plt.close()
    
    # Model Performance (from metrics)
    if metrics:
        plt.figure(figsize=(8, 6))
        precision, recall = metrics['precision'], metrics['recall']
        plt.plot(recall, precision, linewidth=2, color='#667eea', marker='.')
        plt.fill_between(recall, precision, alpha=0.2, color='#667eea')
        plt.xlabel('Recall', fontsize=12, fontweight='bold')
        plt.ylabel('Precision', fontsize=12, fontweight='bold')
        plt.title('Model Precision-Recall', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "precision_recall.png"), dpi=100, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(8, 6))
        plt.bar(['Training', 'Testing'], [metrics['train_acc'], metrics['test_acc']], 
                color=['#667eea', '#764ba2'], alpha=0.7, edgecolor='black', linewidth=2)
        plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
        plt.title('Model Accuracy', fontsize=14, fontweight='bold')
        plt.ylim(0, 1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "train_test_ratio.png"), dpi=100, bbox_inches='tight')
        plt.close()

if __name__ == "__main__":
    app.run(debug=True)
