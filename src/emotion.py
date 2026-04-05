def detect_emotion(text):
    text = text.lower()
    angry_words = ["frustrated", "angry", "worst", "terrible", "annoying"]
    urgent_words = ["urgent", "immediately", "asap", "now", "quick"]
    sad_words = ["sad", "upset", "disappointed", "bad"]
    
    # features
    exclamations = text.count("!")
    is_upper = text.isupper()

    #RULES
    if any(word in text for word in angry_words) or exclamations >= 2 or is_upper:
        return "angry"
    elif any(word in text for word in urgent_words):
        return "urgent"
    elif any(word in text for word in sad_words):
        return "sad"
    else:
        return "neutral"