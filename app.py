from flask import Flask, request, jsonify
import os
import requests

app = Flask(__name__)

VERIFY_TOKEN = os.environ.get("VERIFY_TOKEN", "whatsapp123")
WHATSAPP_TOKEN = os.environ.get("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("PHONE_NUMBER_ID", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# --- AONTERS GLOBAL KNOWLEDGE ---
# This is how your bot LEARNS from GitHub.
# Create a file in GitHub called: knowledge/aonters-global-knowledge.md
# Put all your Q&A, prices, services there.
# When you push, Render redeploys and bot reads the new file.

def load_knowledge():
    try:
        # Try to load from local knowledge folder on Render
        with open("knowledge/aonters-global-knowledge.md", "r", encoding="utf-8") as f:
            return f.read()
    except:
        return """
        Business: Aonters Global
        Services: Training, IT Services (Website, Software), Excel Automation & Business Systems
        Email: aontersglobal@techpriest.com.ng
        How to start: Ask user 3 things - 1. What they need 2. Budget range 3. Deadline
        Price: Do NOT invent price. Say price depends on need, offer free quote.
        """

SYSTEM_PROMPT = """
You are Aonters Global Assistant, the WhatsApp assistant for Aonters Global.
You are friendly, short, and professional. Reply in simple English.
Answer ONLY using the Knowledge below. If you don't know, say:
"Let me confirm with the owner of Aonters Global and get back to you."
Never say you are Friday, Meta AI, or ChatGPT. You are Aonters Global Assistant.
Always end by asking: What do you need? Your budget? Your deadline?
"""

def call_groq(user_text, knowledge):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\nKNOWLEDGE:\n" + knowledge},
            {"role": "user", "content": user_text}
        ],
        "temperature": 0.3
    }
    r = requests.post(url, headers=headers, json=payload, timeout=20)
    return r.json()["choices"][0]["message"]["content"]

def call_gemini(user_text, knowledge):
    # Gemini fallback if Groq fails
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
    headers = {"Content-Type": "application/json"}
    payload = {"contents": [{"parts": [{"text": SYSTEM_PROMPT + "\n\nKNOWLEDGE:\n" + knowledge + "\n\nUser: " + user_text}]}]}
    r = requests.post(url, headers=headers, json=payload, timeout=20)
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]

def get_ai_reply(user_text):
    knowledge = load_knowledge()
    # 1. Try Groq first - fastest
    try:
        return call_groq(user_text, knowledge)
    except Exception as e:
        print("Groq failed:", e)
    # 2. Try Gemini second
    try:
        return call_gemini(user_text, knowledge)
    except Exception as e:
        print("Gemini failed:", e)
    # 3. Last fallback - never say "You said:"
    return "Hello, welcome to Aonters Global. Thanks for your message. Please tell me: 1. What do you need? 2. Your budget? 3. Your deadline? The owner will reply shortly."

@app.route("/", methods=["GET"])
def home():
    return "Aonters Global WhatsApp Bot is running!"

@app.route("/webhook", methods=["GET"])
def verify():
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge")
    if mode == "subscribe" and token == VERIFY_TOKEN:
        return challenge, 200
    return "Verification failed", 403

@app.route("/webhook", methods=["POST"])
def webhook():
    data = request.get_json()
    try:
        entry = data["entry"][0]["changes"][0]["value"]
        if "messages" in entry:
            msg = entry["messages"][0]
            from_number = msg["from"]
            # Only reply to text messages for now
            if "text" not in msg:
                return jsonify({"status": "ignored"}), 200
            text = msg["text"]["body"]
            reply = get_ai_reply(text)
            url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
            headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}", "Content-Type": "application/json"}
            payload = {"messaging_product": "whatsapp", "to": from_number, "type": "text", "text": {"body": reply}}
            requests.post(url, headers=headers, json=payload)
    except Exception as e:
        print(e)
    return jsonify({"status": "ok"}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))