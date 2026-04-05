from src.predict import predict_intent
from responseEngine import generate_response
import random
print("ConvoSense AI 🤖 (type 'exit' to quit)\n")

def add_personality(text):
    prefixes = [
        "Got it — ",
        "Alright, ",
        "I see — ",
        "Okay, "
    ] 
    return random.choice(prefixes) + text 

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    intent = predict_intent(user_input)
    response = generate_response(intent,user_input)

    print(f"Bot: {add_personality(response)}\n")