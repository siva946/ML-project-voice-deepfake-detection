import os
import numpy as np
import pandas as pd
import librosa
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

# --------------------
# Paths
# --------------------
DATASET_DIR = "dataset"
OUTPUT_CSV = "features.csv"
MODEL_PATH = "audio_deepfake_model.pkl"
PLOTS_DIR = os.path.join("static", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# --------------------
# Feature Extraction
# --------------------
def extract_features(file_path):
    """Extract MFCC features from audio file"""
    try:
        audio, sr = librosa.load(file_path, sr=None)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return mfccs_scaled
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return None

def load_data():
    features, labels = [], []
    for label, folder in enumerate(["real", "fake"]):
        folder_path = os.path.join(DATASET_DIR, folder)
        for file in os.listdir(folder_path):
            if file.endswith((".wav", ".mp3")):
                file_path = os.path.join(folder_path, file)
                data = extract_features(file_path)
                if data is not None:
                    features.append(data)
                    labels.append(label)
    return np.array(features), np.array(labels)

# --------------------
# Training Pipeline
# --------------------
def main():
    print(" Loading dataset...")
    X, y = load_data()

    # Save features.csv
    df = pd.DataFrame(X)
    df["label"] = y
    df.to_csv(OUTPUT_CSV, index=False)
    print(f" Features saved to {OUTPUT_CSV}")

    # Train/test split
    print(" Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train model
    print(" Training model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, MODEL_PATH)
    print(f" Model saved to {MODEL_PATH}")

    # Evaluate
    print(" Evaluating model...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f" Accuracy: {acc*100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # --------------------
    # Plots
    # --------------------
    # 1. Accuracy (Train vs Test)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    plt.bar(["Train", "Test"], [train_acc, test_acc], color=["blue", "green"])
    plt.title("Training vs Testing Accuracy")
    plt.ylabel("Accuracy")
    plt.savefig(os.path.join(PLOTS_DIR, "accuracy.png"))
    plt.close()

    # 2. Precision-Recall Curve
    y_scores = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_scores)
    plt.plot(recall, precision, marker=".")
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.savefig(os.path.join(PLOTS_DIR, "precision_recall.png"))
    plt.close()

    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plt.close()

    # 4. Train/Test ratio pie chart
    sizes = [len(X_train), len(X_test)]
    labels = ["Train", "Test"]
    plt.pie(sizes, labels=labels, autopct="%1.1f%%", colors=["skyblue", "orange"])
    plt.title("Train/Test Split Ratio")
    plt.savefig(os.path.join(PLOTS_DIR, "train_test_ratio.png"))
    plt.close()

    print(f" Plots saved in {PLOTS_DIR}")

if __name__ == "__main__":
    main()

