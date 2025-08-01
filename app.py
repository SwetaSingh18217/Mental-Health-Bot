import streamlit as st
from transformers import pipeline
import time
import random


@st.cache_resource
def load_emotion_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",  # Hugging Face Hub model
        return_all_scores=False
    )

emotion_classifier = load_emotion_model()


GREETINGS = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
GOODBYES = ["bye", "goodbye", "see you", "take care", "quit", "exit"]

FOLLOW_UPS = {
    "sadness": [
        "I’m here for you. Has this been happening for a while?",
        "That sounds tough. Do you want to talk about what’s been stressing you?",
        "It’s okay to feel this way. Would you like me to guide you through a quick breathing exercise?"
    ],
    "joy": [
        "That’s great! What’s been making you feel happy?",
        "Love to hear that! How can we keep the positivity going?",
        "Happiness is contagious — what sparked it?"
    ],
    "anger": [
        "I understand you’re upset. Do you want to vent about it?",
        "It’s okay to be angry sometimes. Want to share what caused it?",
        "What happened that made you feel this way?"
    ],
    "fear": [
        "That sounds scary. Do you want to share more?",
        "You’re safe here — what happened?",
        "It’s okay, I’m here for you. Was it something recent?"
    ],
    "neutral": [
        "I see. Tell me more about that.",
        "Interesting. How does that make you feel?",
        "Can you explain more?"
    ]
}

def get_bot_reply(user_msg, last_emotion):
    msg = user_msg.lower().strip()

    if any(greet in msg for greet in GREETINGS):
        return "Hello! 👋 How are you feeling today?", None
    if any(bye in msg for bye in GOODBYES):
        return "Goodbye! 💙 Take care of yourself.", None

    
    results = emotion_classifier(user_msg)
    emotion = results[0]['label']

  
    possible_replies = FOLLOW_UPS.get(emotion.lower(), FOLLOW_UPS["neutral"])
    if last_emotion == emotion:
        reply = random.choice(possible_replies[1:])  
    else:
        reply = random.choice(possible_replies)

    return f"{reply} *(Detected: {emotion})*", emotion


st.set_page_config(page_title="Mental Health Chatbot", page_icon="💬")

st.markdown("<h1 style='text-align:center;'>💬 Mental Health Chatbot</h1>", unsafe_allow_html=True)
st.write("Talk to me, and I'll respond based on your emotions. (Model loaded from Hugging Face)")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_emotion" not in st.session_state:
    st.session_state.last_emotion = None


for chat in st.session_state.messages:
    if chat["role"] == "user":
        st.markdown(
            f"<div style='background-color:#292152;padding:8px;border-radius:10px;margin:5px;'><b>🧑 You:</b> {chat['content']}</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"<div style='background-color:#125422;padding:8px;border-radius:10px;margin:5px;'><b>🤖 Bot:</b> {chat['content']}</div>",
            unsafe_allow_html=True
        )


with st.form("chat_form", clear_on_submit=True):
    user_input = st.text_input("Type your message...", "")
    submitted = st.form_submit_button("Send")

if submitted and user_input.strip():
   
    st.session_state.messages.append({"role": "user", "content": user_input})

    
    with st.spinner("🤖 Bot is typing..."):
        time.sleep(1.0)

    
    reply, emotion = get_bot_reply(user_input, st.session_state.last_emotion)

 
    if emotion:
        st.session_state.last_emotion = emotion

   
    st.session_state.messages.append({"role": "bot", "content": reply})

    st.rerun()
