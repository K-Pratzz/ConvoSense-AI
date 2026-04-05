import random
def extract_keywords(text):
    words = text.lower().split()
    important = [w for w in words if len(w) > 4]
    return important[:3]

# RESPONSES DATABASE

responses = {
    "lost_card": [
        "It looks like you've lost your card. Please block it immediately to stay safe.",
        "Losing a card can be stressful. I recommend blocking it right away using your app.",
        "You should block your card immediately to prevent any misuse."
    ],

    "card_arrival": [
        "Your card is already on its way and should reach you soon.",
        "Delivery usually takes a few days. It should arrive shortly.",
        "Your card has been dispatched and will be delivered soon."
    ],

    "balance_query": [
        "You can check your balance directly in your banking app.",
        "Your account balance is available in your dashboard.",
        "Just log into your account to see your latest balance."
    ],

    "transfer_issue": [
        "There might be a temporary issue. Try again after some time.",
        "Check your transaction details once and try again.",
        "Let me know more details so I can help you better with this transfer issue."
    ],

    "login_issue": [
        "Try resetting your password once. That usually fixes login issues.",
        "Make sure your credentials are correct or try the forgot password option.",
        "Login issues can happen — resetting your password might help."
    ],

    "payment_issue": [
        "Sometimes payments take time. Please check your transaction status.",
        "It could be a temporary issue. Try again after a few minutes.",
        "Check if the payment was deducted or failed before retrying."
    ],

    "fallback": [
        "I'm not completely sure I understood. Can you explain a bit more?",
        "I want to help, but I need more details from you.",
        "Could you rephrase that so I can assist better?"
    ]
}

from src.emotion import detect_emotion

def generate_response(intent, user_input):
    keywords = extract_keywords(user_input)
    emotion = detect_emotion(user_input)

    if intent not in responses or len(responses[intent]) == 0:
        base = random.choice(responses["fallback"])
    else:
        base = random.choice(responses[intent])

    # keyword context
    keyword_part = f" regarding {' '.join(keywords[:2])}" if keywords else ""

    # EMOTION HANDLING

    if emotion == "angry":
        return f"I understand this is frustrating. {base}{keyword_part}. Let me help you fix this quickly."

    elif emotion == "urgent":
        return f"I see this is urgent. {base}{keyword_part}. Please follow this immediately."

    elif emotion == "sad":
        return f"I’m sorry you're feeling this way. {base}{keyword_part}. I’m here to help."

    else:
        return f"{base}{keyword_part}."