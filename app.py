import streamlit as st
from src.predict import predict_intent
from src.responseEngine import generate_response


st.title("🤖 ConvoSense AI")
st.caption("Smart NLP Chatbot | Intent Detection + Human-like Responses")

if "chat" not in st.session_state:
    st.session_state.chat = []

user_input = st.text_input("Type your message...")

if st.button("Send"):

    if user_input.strip() == "":
        st.warning("Enter something")
    else:
        intent = predict_intent(user_input)
        response = generate_response(intent, user_input)

        # Save chat
        st.session_state.chat.append(("user", user_input))
        st.session_state.chat.append(("bot", response, intent))

for msg in st.session_state.chat:
    if msg[0] == "user":
        st.markdown(
            f"""
            <div style='text-align:left; background:brown;color:yellow;height:auto; padding:6px; border-radius:10px; margin:5px'>
                <b>You:</b> {msg[1]}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div style='text-align:left; background:brown; color: white;height:auto;padding:6px; border-radius:10px; margin:5px'>
                <b>Bot:</b> {msg[1]} <br>
                <small style='color:black;background:yellow;'>Intent: {msg[2]}</small>
            </div>
            """,
            unsafe_allow_html=True
        )