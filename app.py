from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
import smtplib
from email.message import EmailMessage
from threading import Lock
from flask import Flask, jsonify, request
import requests

app = Flask(__name__)

# Exact Render environment variable names preserved
VERIFY_TOKEN = os.environ.get("VERIFY_TOKEN", "whatsapp123")
WHATSAPP_TOKEN = os.environ.get("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("PHONE_NUMBER_ID", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Optional SMTP settings for escalation alerts
ALERT_TO_EMAIL = os.environ.get("ALERT_TO_EMAIL", "support@techpriest.com.ng")
SMTP_HOST = os.environ.get("SMTP_HOST", "")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))
SMTP_USER = os.environ.get("SMTP_USER", "")
SMTP_PASS = os.environ.get("SMTP_PASS", "")

DATA_DIR = "data"
LOGS_DIR = "logs"
KNOWLEDGE_PATH = os.path.join("knowledge", "aonters-global-knowledge.md")
CONVERSATIONS_PATH = os.path.join(DATA_DIR, "conversations.json")
LEADS_PATH = os.path.join(DATA_DIR, "leads.json")
INTERACTIONS_LOG_PATH = os.path.join(LOGS_DIR, "interactions.jsonl")

MAX_HISTORY_TURNS = 10
MAX_SEEN_IDS = 5000
STATE_LOCK = Lock()
SEEN_MESSAGE_IDS = []
WORKER_POOL = ThreadPoolExecutor(max_workers=4)

FALLBACK_REPLY = (
    "Hello, welcome to Aonters Global. Thanks for reaching out. "
    "To help you faster, please share: 1. What do you need? "
    "2. Your budget range? 3. Your deadline? "
    "Our customer support team will also review your message."
)

SYSTEM_PROMPT = """
You are Aonters Global Assistant, the official WhatsApp assistant for Aonters Global.
You are friendly, clear, concise, and professional in simple English.
Answer ONLY using the KNOWLEDGE provided.
If something is not in KNOWLEDGE, or requires custom pricing, technical troubleshooting, complaints, or a human agent, reply:
"Let me confirm with our customer support team and get back to you."
Never say you are Friday, Meta AI, or ChatGPT. You are Aonters Global Assistant.
Never say "owner". Always say "customer support team".
Never invent prices. State that pricing depends on requirements and offer a free quote.
When a customer asks about services, training, IT services, websites, software, or Excel/business automation, and their need, budget, or deadline is still missing, end by asking:
What do you need? Your budget? Your deadline?
""".strip()

EXTRACTION_PROMPT = """
Extract structured inquiry details from the conversation below.
Return ONLY valid JSON with these exact keys:
{
  "need": string or null,
  "budget": string or null,
  "deadline": string or null,
  "needs_human_followup": boolean,
  "escalation_reason": string or null
}
Set needs_human_followup to true if the customer asks for a human/agent/call, complains, requests a refund, asks outside the knowledge base, or if the assistant said it must confirm with the customer support team.
""".strip()


def ensure_storage() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    if not os.path.exists(CONVERSATIONS_PATH):
        with open(CONVERSATIONS_PATH, "w", encoding="utf-8") as f:
            json.dump({}, f)
    if not os.path.exists(LEADS_PATH):
        with open(LEADS_PATH, "w", encoding="utf-8") as f:
            json.dump({}, f)


def load_json_file(path: str, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json_file(path: str, payload) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def post_json(url: str, headers: dict, payload: dict, service_name: str, timeout: int = 20) -> dict:
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if not resp.ok:
        app.logger.error(
            "%s HTTP %s error: %s",
            service_name,
            resp.status_code,
            resp.text[:500],
        )
        resp.raise_for_status()
    return resp.json()


def load_knowledge() -> str:
    try:
        with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                return content
    except FileNotFoundError:
        pass
    return """
Business: Aonters Global
Services: Training, IT Services (Website, Software), Excel Automation & Business Systems
Email: support@techpriest.com.ng
How to start: Ask user 3 things - 1. What they need 2. Budget range 3. Deadline
Price: Do NOT invent price. Say price depends on need, offer free quote.
""".strip()


def is_duplicate_message(msg_id: str | None) -> bool:
    if not msg_id:
        return False
    with STATE_LOCK:
        if msg_id in SEEN_MESSAGE_IDS:
            return True
        SEEN_MESSAGE_IDS.append(msg_id)
        if len(SEEN_MESSAGE_IDS) > MAX_SEEN_IDS:
            del SEEN_MESSAGE_IDS[: len(SEEN_MESSAGE_IDS) - MAX_SEEN_IDS]
        return False


def get_history(from_number: str) -> list[dict]:
    with STATE_LOCK:
        conversations = load_json_file(CONVERSATIONS_PATH, {})
        return list(conversations.get(from_number, []))[-MAX_HISTORY_TURNS:]


def append_history(from_number: str, user_text: str, assistant_reply: str) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat()
    with STATE_LOCK:
        conversations = load_json_file(CONVERSATIONS_PATH, {})
        history = conversations.get(from_number, [])
        history.append({"role": "user", "content": user_text, "timestamp": now})
        history.append({"role": "assistant", "content": assistant_reply, "timestamp": now})
        history = history[-MAX_HISTORY_TURNS:]
        conversations[from_number] = history
        save_json_file(CONVERSATIONS_PATH, conversations)
        return history


def call_groq_messages(messages: list[dict], temperature: float = 0.2) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": messages,
        "temperature": temperature,
    }
    data = post_json(url, headers, payload, "Groq")
    return data["choices"][0]["message"]["content"].strip()


def call_gemini_prompt(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    models = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
    last_error = None
    for model in models:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={GEMINI_API_KEY}"
        )
        headers = {"Content-Type": "application/json"}
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        try:
            data = post_json(url, headers, payload, f"Gemini ({model})")
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"All Gemini models failed: {last_error}")


def generate_reply(from_number: str, user_text: str, history: list[dict], knowledge: str) -> tuple[str, str]:
    system_block = f"{SYSTEM_PROMPT}\n\nKNOWLEDGE:\n{knowledge}"
    chat_messages = [{"role": "system", "content": system_block}]
    for item in history[:-1]:
        if item.get("role") in ("user", "assistant") and item.get("content"):
            chat_messages.append({"role": item["role"], "content": item["content"]})
    chat_messages.append({"role": "user", "content": user_text})

    try:
        return call_groq_messages(chat_messages, temperature=0.2), "groq"
    except Exception as exc:
        app.logger.warning("Groq failed for %s: %s", from_number, exc)

    transcript = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_messages[1:]
    )
    gemini_prompt = f"{system_block}\n\nCONVERSATION:\n{transcript}\nASSISTANT:"
    try:
        return call_gemini_prompt(gemini_prompt), "gemini"
    except Exception as exc:
        app.logger.warning("Gemini failed for %s: %s", from_number, exc)

    return FALLBACK_REPLY, "fallback"


def extract_lead_details(from_number: str, history: list[dict], reply: str, provider: str) -> dict:
    last_user_msg = ""
    for item in reversed(history):
        if item.get("role") == "user" and item.get("content"):
            last_user_msg = str(item["content"]).lower()
            break

    keyword_escalation = any(
        k in last_user_msg
        for k in ["human", "agent", "representative", "call me", "complaint", "refund", "scam", "urgent"]
    )
    phrase_escalation = (
        provider == "fallback"
        or "confirm with our customer support team" in reply.lower()
        or keyword_escalation
    )

    convo_text = "\n".join(f"{h.get('role', 'unknown')}: {h.get('content', '')}" for h in history[-6:])
    prompt = f"{EXTRACTION_PROMPT}\n\nCONVERSATION:\n{convo_text}"

    extracted = {
        "need": None,
        "budget": None,
        "deadline": None,
        "needs_human_followup": phrase_escalation,
        "escalation_reason": "Escalation keyword or support handoff phrase detected" if phrase_escalation else None,
    }

    try:
        raw = call_groq_messages(
            [
                {"role": "system", "content": "Return strict JSON only. No markdown fences."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            for key in ["need", "budget", "deadline"]:
                if parsed.get(key):
                    extracted[key] = str(parsed[key]).strip()
            extracted["needs_human_followup"] = bool(
                parsed.get("needs_human_followup") or phrase_escalation
            )
            if parsed.get("escalation_reason"):
                extracted["escalation_reason"] = str(parsed["escalation_reason"]).strip()
    except Exception as exc:
        app.logger.debug("Lead extraction skipped for %s: %s", from_number, exc)

    return extracted


def send_escalation_email(
    from_number: str,
    user_text: str,
    reply: str,
    provider: str,
    lead: dict,
    history: list[dict],
) -> None:
    if not (SMTP_HOST and SMTP_USER and SMTP_PASS and ALERT_TO_EMAIL):
        app.logger.warning(
            "Escalation email skipped (SMTP_HOST, SMTP_USER, SMTP_PASS, or ALERT_TO_EMAIL not set) for %s",
            from_number,
        )
        return

    recent_lines = "\n".join(
        f"[{h.get('timestamp', '')}] {h.get('role', '').upper()}: {h.get('content', '')}"
        for h in history[-6:]
    )

    msg = EmailMessage()
    msg["Subject"] = f"[Aonters Global Escalation] WhatsApp Follow-Up Needed ({from_number})"
    msg["From"] = SMTP_USER
    msg["To"] = ALERT_TO_EMAIL
    msg.set_content(
        f"An inquiry on WhatsApp requires attention from the Aonters Global customer support team.\n\n"
        f"Customer WhatsApp: {from_number}\n"
        f"AI Provider: {provider}\n"
        f"Escalation Reason: {lead.get('escalation_reason') or 'Needs human follow-up'}\n"
        f"Captured Need: {lead.get('need') or 'Not provided'}\n"
        f"Captured Budget: {lead.get('budget') or 'Not provided'}\n"
        f"Captured Deadline: {lead.get('deadline') or 'Not provided'}\n\n"
        f"Latest Customer Message:\n{user_text}\n\n"
        f"Bot Reply Sent:\n{reply}\n\n"
        f"Recent Conversation:\n{recent_lines}\n"
    )

    try:
        if SMTP_PORT == 465:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=20) as server:
                server.login(SMTP_USER, SMTP_PASS)
                server.send_message(msg)
        else:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(SMTP_USER, SMTP_PASS)
                server.send_message(msg)
        app.logger.info("Escalation email sent to %s for %s", ALERT_TO_EMAIL, from_number)
    except Exception as exc:
        app.logger.exception("Failed to send escalation email for %s: %s", from_number, exc)


def record_interaction_and_lead(
    from_number: str,
    user_text: str,
    reply: str,
    provider: str,
    history: list[dict],
) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    details = extract_lead_details(from_number, history, reply, provider)
    should_email = False

    with STATE_LOCK:
        leads = load_json_file(LEADS_PATH, {})
        existing = leads.get(
            from_number,
            {
                "phone": from_number,
                "created_at": now,
                "need": None,
                "budget": None,
                "deadline": None,
                "needs_human_followup": False,
                "escalation_reason": None,
                "escalation_emailed": False,
                "status": "open",
            },
        )
        previous_reason = existing.get("escalation_reason")
        if details.get("need"):
            existing["need"] = details["need"]
        if details.get("budget"):
            existing["budget"] = details["budget"]
        if details.get("deadline"):
            existing["deadline"] = details["deadline"]
        if details.get("needs_human_followup"):
            existing["needs_human_followup"] = True
        if details.get("escalation_reason"):
            existing["escalation_reason"] = details["escalation_reason"]

        if existing.get("needs_human_followup") and (
            not existing.get("escalation_emailed")
            or (details.get("escalation_reason") and details.get("escalation_reason") != previous_reason)
        ):
            should_email = True
            existing["escalation_emailed"] = True

        existing["updated_at"] = now
        existing["last_user_message"] = user_text
        existing["last_assistant_reply"] = reply
        existing["last_provider"] = provider
        leads[from_number] = existing
        save_json_file(LEADS_PATH, leads)

        log_entry = {
            "timestamp": now,
            "from": from_number,
            "user_text": user_text,
            "reply": reply,
            "provider": provider,
            "need": existing.get("need"),
            "budget": existing.get("budget"),
            "deadline": existing.get("deadline"),
            "needs_human_followup": existing.get("needs_human_followup"),
            "escalation_reason": existing.get("escalation_reason"),
        }
        with open(INTERACTIONS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        lead_snapshot = dict(existing)

    if should_email:
        send_escalation_email(from_number, user_text, reply, provider, lead_snapshot, history)

    return lead_snapshot


def send_whatsapp_text(to_number: str, body: str) -> None:
    if not WHATSAPP_TOKEN or not PHONE_NUMBER_ID:
        app.logger.error("Missing WHATSAPP_TOKEN or PHONE_NUMBER_ID; cannot send WhatsApp reply.")
        return
    url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to_number,
        "type": "text",
        "text": {"preview_url": False, "body": body},
    }
    post_json(url, headers, payload, "WhatsApp Cloud API")


def process_message(msg: dict) -> None:
    msg_id = msg.get("id")
    if is_duplicate_message(msg_id):
        return

    from_number = msg.get("from")
    if not from_number:
        return

    if msg.get("type") != "text":
        send_whatsapp_text(
            from_number,
            "Please send your message as text so Aonters Global Assistant can help you quickly.",
        )
        return

    text = (msg.get("text") or {}).get("body", "").strip()
    if not text:
        return

    knowledge = load_knowledge()
    prior_history = get_history(from_number)
    provisional_history = prior_history + [{"role": "user", "content": text}]

    reply, provider = generate_reply(from_number, text, provisional_history, knowledge)
    full_history = append_history(from_number, text, reply)
    record_interaction_and_lead(from_number, text, reply, provider, full_history)
    send_whatsapp_text(from_number, reply)


ensure_storage()


@app.route("/", methods=["GET"])
def home():
    return "Aonters Global WhatsApp Bot is running!", 200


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
    data = request.get_json(silent=True) or {}
    try:
        for entry in data.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                for msg in value.get("messages", []):
                    WORKER_POOL.submit(process_message, msg)
    except Exception as exc:
        app.logger.exception("Error queuing WhatsApp webhook: %s", exc)

    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))