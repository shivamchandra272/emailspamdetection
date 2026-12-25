"""
Automated verification tests for the Spam Email Detection FastAPI backend
and trained scikit-learn ensemble model.
"""

from server import EmailRequest, classify_email, get_metrics, health


def test_health_and_metrics():
    h = health()
    assert h["status"] == "ok"

    data = get_metrics()
    assert data["accuracy"] >= 90.0
    assert data["precision"] >= 90.0
    assert data["recall"] >= 90.0
    print("Metrics check passed:", data)


def test_spam_and_ham_predictions():
    cases = [
        # Clear Spam
        (
            {
                "subject": "URGENT Prize Winner!",
                "sender": "rewards@claim-bonus.xyz",
                "body": "Congratulations! Click here to win a prize of $5,000 cash bonus. Limited time, act now!",
            },
            "Spam",
        ),
        # Phishing
        (
            {
                "subject": "Account Suspended",
                "sender": "alert@bank-verify-portal.ru",
                "body": "Your banking password expired. Click here immediately to verify your account and bank details.",
            },
            "Spam",
        ),
        # Obfuscated spam
        (
            {
                "subject": "Fr3e Pr1ze",
                "sender": "promo@win-now.top",
                "body": "C1ick h3re to w1n a fr3e pr1ze! Limited t1me 0ffer, act n0w!",
            },
            "Spam",
        ),
        # Legitimate Work Email
        (
            {
                "subject": "Q4 Sprint & Standup Notes",
                "sender": "alex.morgan@company.io",
                "body": "Hi team, attached please find the meeting agenda for tomorrow morning team standup. Best regards, Alex.",
            },
            "Ham",
        ),
        # Legitimate Receipt
        (
            {
                "subject": "Order Receipt #48291",
                "sender": "orders@cloudstore.com",
                "body": "Thanks for your purchase! Your order confirmed and shipped via standard delivery. Invoice attached.",
            },
            "Ham",
        ),
        # Hard negative (legitimate 2FA/security notice without phishing)
        (
            {
                "subject": "Your two-factor authentication code",
                "sender": "no-reply@acme.dev",
                "body": "Your two-factor authentication code is 482910. This code expires in 10 minutes. If you did not request this, change your password in settings.",
            },
            "Ham",
        ),
    ]

    for payload, expected in cases:
        out = classify_email(EmailRequest(**payload))
        print(
            f"Case '{payload['subject']}' -> {out['label']} ({out['probability']}%) "
            f"[expected {expected}] | spam_phrases={out['matched_spam_phrases']}"
        )
        assert out["label"] == expected, f"Faulty answer for {payload['subject']}: got {out}"


if __name__ == "__main__":
    test_health_and_metrics()
    test_spam_and_ham_predictions()
    print("ALL BACKEND TESTS PASSED!")
