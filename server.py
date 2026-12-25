"""
FastAPI Backend for Spam Email Detection.
Serves the trained scikit-learn TF-IDF + Soft-Voting Ensemble model
at /api/classify and /api/metrics, plus the static dashboard frontend.
"""

import json
import re
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure custom transformer is importable for joblib unpickling
import features  # noqa: F401
from train import train_and_save

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
MODEL_PATH = BACKEND_DIR / "spam_model.joblib"
METRICS_PATH = BACKEND_DIR / "model_metrics.json"

if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    train_and_save()

MODEL = joblib.load(MODEL_PATH)
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

# Extract word TF-IDF + LogisticRegression weights for phrase attribution
WORD_VECTORIZER = MODEL.named_steps["features"].transformer_list[0][1]
LR_ESTIMATOR = MODEL.named_steps["classifier"].named_estimators_["logistic_reg"]
WORD_VOCAB = WORD_VECTORIZER.vocabulary_
LR_COEFS = LR_ESTIMATOR.coef_[0]

KNOWN_SPAM_PHRASES = [
    "win a prize", "click here", "urgent", "verify your account", "claim now",
    "free money", "limited time", "act now", "wire transfer", "account suspended",
    "congratulations", "cash bonus", "bank details", "password expired",
    "100% free", "risk free", "winner", "lottery", "crypto giveaway",
    "gift card", "tax refund", "credit card", "permanently locked",
]

KNOWN_HAM_PHRASES = [
    "team standup", "meeting agenda", "pull request", "order confirmed",
    "best regards", "quarterly review", "attached please find", "invoice",
    "onboarding", "deployment", "unit tests", "customer support",
]

app = FastAPI(title="Spam Email Detection ML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmailRequest(BaseModel):
    subject: str = ""
    sender: str = ""
    body: str = ""


def extract_attributions(text: str):
    """Find top spam & ham tokens/phrases actually present in the email text."""
    lower = text.lower()
    matched_spam = [p for p in KNOWN_SPAM_PHRASES if p in lower]
    matched_ham = [p for p in KNOWN_HAM_PHRASES if p in lower]

    # Also inspect learned LogisticRegression n-gram weights for words present in text
    tokens = set(re.findall(r"[a-z]{3,}", lower))
    scored_spam = []
    scored_ham = []

    for tok in tokens:
        idx = WORD_VOCAB.get(tok)
        if idx is not None and idx < len(LR_COEFS):
            w = float(LR_COEFS[idx])
            if w > 0.75 and not any(tok in p for p in matched_spam):
                scored_spam.append((w, tok))
            elif w < -0.75 and not any(tok in p for p in matched_ham):
                scored_ham.append((w, tok))

    scored_spam.sort(reverse=True)
    scored_ham.sort()

    matched_spam.extend([t for _, t in scored_spam[:6]])
    matched_ham.extend([t for _, t in scored_ham[:4]])

    return matched_spam, matched_ham


@app.get("/api/health")
def health():
    return {"status": "ok", "model": METRICS.get("model_name")}


@app.get("/api/metrics")
def get_metrics():
    return METRICS


@app.post("/api/classify")
def classify_email(req: EmailRequest):
    combined = " ".join(part.strip() for part in [req.subject, req.sender, req.body] if part.strip())
    if not combined:
        return {
            "label": "Ham",
            "probability": 2,
            "matched_spam_phrases": [],
            "matched_ham_phrases": [],
            "model": "scikit-learn Ensemble",
        }

    probs = MODEL.predict_proba([combined])[0]
    spam_prob = int(round(float(probs[1]) * 100))
    spam_prob = max(1, min(99, spam_prob))
    label = "Spam" if spam_prob >= 50 else "Ham"

    matched_spam, matched_ham = extract_attributions(combined)

    return {
        "label": label,
        "probability": spam_prob,
        "matched_spam_phrases": matched_spam,
        "matched_ham_phrases": matched_ham,
        "model": "scikit-learn Ensemble",
    }


@app.get("/")
def serve_index():
    return FileResponse(ROOT_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(ROOT_DIR)), name="static")
