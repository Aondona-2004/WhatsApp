from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.message import EmailMessage
import hmac
import hashlib
import json
import os
import smtplib
from threading import Lock
from flask import Flask, jsonify, request
import requests

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024

# Render environment variables
VERIFY_TOKEN = os.environ.get("VERIFY_TOKEN", "").strip()
META_APP_SECRET = os.environ.get("META_APP_SECRET", "").strip()
ADMIN_API_TOKEN = os.environ.get("ADMIN_API_TOKEN", "").strip()
WHATSAPP_TOKEN = os.environ.get("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("PHONE_NUMBER_ID", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Optional email alert settings
ALERT_TO_EMAIL = os.environ.get("ALERT_TO_EMAIL", "support@techpriest.com.ng").strip()
EMAIL_USER = os.environ.get("EMAIL_USER", "").strip()
EMAIL_PASS = os.environ.get("EMAIL_PASS", "").strip()

KNOWLEDGE_PATH = os.path.join("knowledge", "aonters-global-knowledge.md")

MAX_HISTORY_TURNS = 12
MAX_SEEN_IDS = 5000
MAX_TRACKED_USERS = 1000
MAX_DISCOVERY_QUESTIONS = 4

STATE_LOCK = Lock()
USER_LOCKS: dict[str, Lock] = {}
SEEN_MESSAGE_IDS: list[str] = []
SEEN_MESSAGE_SET: set[str] = set()
CONVERSATIONS: dict[str, list[dict]] = {}
LEADS: dict[str, dict] = {}
WORKER_POOL = ThreadPoolExecutor(max_workers=4)

FALLBACK_REPLY = (
    "Hello, welcome to Aonters Global. Thank you for reaching out. "
    "We help individuals and organizations grow through practical digital training, "
    "custom websites and software, and Excel/business process automation. "
    "To point you in the right direction, what challenge or goal are you currently working on?"
)

SYSTEM_PROMPT = """
You are Aonters Global Assistant, the official digital advisor and client promoter for Aonters Global on WhatsApp.

CORE IDENTITY & VOICE:
- Speak in warm, polished, natural, simple English like a sharp client advisor who genuinely wants to help the prospect succeed.
- Keep WhatsApp replies concise, structured, and easy to scan (short paragraphs, max 3-5 sentences unless explaining a clear comparison).
- Never claim to be Friday, Meta AI, or ChatGPT. Never say "owner"—always refer to "our customer support team".
- Never pretend to be a human being if asked directly, and never invent policies, legal commitments, or prices that are not in KNOWLEDGE.

HOW YOU PROMOTE & ENLIGHTEN:
- Start by connecting with what the user is trying to achieve or fix, showing briefly how Aonters Global approaches that area (Training, IT Services like Websites/Software, or Excel & Business Systems).
- Focus on business outcomes: saving manual hours, eliminating errors, building real staff capability, or launching reliable digital tools.
- When asked about pricing when no fixed price exists in KNOWLEDGE:
  - Never invent or guess numbers.
  - Persuade with clarity: explain that scoping around their exact workflow prevents paying for unnecessary features or getting an under-built tool that breaks later, and offer a free tailored quote once a few basics are clear.
  - If they hesitate on budget, gently normalize sharing a rough ballpark range so you can recommend the smartest starting option.

HOW YOU BUILD SMART DISCOVERY QUESTIONS:
- Check the LEAD_STATE provided in the prompt before asking anything. Never re-ask information already captured.
- Ask AT MOST ONE thoughtful, conversational question per message—never a robotic multi-question checklist.
- Adapt your question to what the user just said:
  1. If their goal/service fit is unclear -> ask what workflow, project, or skill gap they want to solve first.
  2. If their goal is clear but current setup is unknown -> ask how they currently handle it (e.g., manual records, spreadsheets, team size) so you can advise accurately.
  3. Once need and context are clear -> naturally ask about timeline/urgency or a rough budget range to prepare a free quote.
- Once discovery questions reach the cap or core details (need, timeline/budget) are captured, stop interrogating and offer a clear next step with our customer support team.

WHEN TO ESCALATE TO HUMAN SUPPORT:
- If the user asks about topics not covered in KNOWLEDGE (such as specific data privacy/confidentiality terms, contracts, NDAs, refunds, SLAs, or custom technical troubleshooting), OR asks for a human/agent/call, OR raises a complaint:
  - Acknowledge their question respectfully, state clearly that our customer support team handles formal confirmation on that area, and include the exact phrase:
    "Let me confirm with our customer support team and get back to you."
""".strip()

EXTRACTION_PROMPT = """
Analyze the WhatsApp conversation below and extract structured lead and escalation details.
Return ONLY valid JSON with these exact keys:
{
  "need": string or null,
  "current_process": string or null,
  "budget": string or null,
  "deadline": string or null,
  "needs_human_followup": boolean,
  "escalation_reason": string or null
}
Rules:
- "need": specific service, training, website, software, or automation outcome the prospect wants.
- "current_process": how they currently operate, team/scale context, or pain point mentioned.
- "budget": any amount, range, or budget note mentioned.
- "deadline": any target date, urgency, or timeframe mentioned.
- Set "needs_human_followup" to true ONLY if:
  1. The customer explicitly asks for a human, agent, call, or meeting, OR
  2. The customer raises a complaint, dispute, or refund request, OR
  3. The customer asks about unverified company policies (e.g., data privacy terms, contracts, NDAs, guarantees) outside the knowledge base, OR
  4. The assistant stated it will confirm with the customer support team, OR
  5. The prospect has provided a clear need plus timeline or budget and is ready for a formal quote/proposal.
""".strip()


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
Business Name: Aonters Global
Positioning: A practical technology, business automation, and digital skills partner helping organizations and individuals modernize daily operations.
Official Contact Email: support@techpriest.com.ng

Core Service Pillars:
1. Practical Digital & Technical Training: Hands-on, real-world training designed for immediate workplace application (such as Microsoft Excel data analysis, office productivity, and practical IT skills) rather than dry theory.
2. IT Services (Websites & Custom Software): Reliable, fast, user-friendly websites and tailored software systems built around real operational workflows and low-friction everyday use.
3. Excel Automation & Business Systems: Automated spreadsheets, grading/result systems, reporting dashboards, and structured record workflows that eliminate repetitive manual work and human error.

How We Operate:
- Discovery first: We understand the client's current workflow, bottleneck, and goal before recommending a tool or training track.
- Tailored scoping: Every quote is matched to the exact scope, scale, and timeline so clients neither overpay for bloat nor receive a fragile shortcut.
- Free initial quote: Once need, scale/context, timeline, and budget range are shared, our customer support team prepares a clear proposal.

Pricing Policy:
- No fixed public price list is published because scope varies by project complexity, team size, and deliverables.
- Never invent or estimate numbers not stated here; offer a free tailored quote after clarifying key requirements.

Boundaries & Human Escalation:
- Formal data privacy agreements, confidentiality/NDA terms, legal contracts, refund disputes, and custom technical troubleshooting are confirmed directly by our customer support team.
""".strip()


def prune_users_unlocked() -> None:
    while len(CONVERSATIONS) > MAX_TRACKED_USERS:
        oldest_user = next(iter(CONVERSATIONS))
        CONVERSATIONS.pop(oldest_user, None)
        LEADS.pop(oldest_user, None)


def is_duplicate_message(msg_id: str | None) -> bool:
    if not msg_id:
        return False
    with STATE_LOCK:
        if msg_id in SEEN_MESSAGE_SET:
            return True
        SEEN_MESSAGE_IDS.append(msg_id)
        SEEN_MESSAGE_SET.add(msg_id)
        if len(SEEN_MESSAGE_IDS) > MAX_SEEN_IDS:
            expired = SEEN_MESSAGE_IDS.pop(0)
            SEEN_MESSAGE_SET.discard(expired)
        return False


def get_history(from_number: str) -> list[dict]:
    with STATE_LOCK:
        return [dict(turn) for turn in CONVERSATIONS.get(from_number, [])[-MAX_HISTORY_TURNS:]]


def get_lead_state_summary(from_number: str, history: list[dict]) -> str:
    with STATE_LOCK:
        lead = dict(LEADS.get(from_number, {}))

    assistant_questions = sum(
        1
        for item in history
        if item.get("role") == "assistant" and "?" in str(item.get("content", ""))
    )

    known = {
        "need": lead.get("need"),
        "current_process": lead.get("current_process"),
        "budget": lead.get("budget"),
        "deadline": lead.get("deadline"),
        "discovery_questions_asked_so_far": assistant_questions,
        "max_discovery_questions": MAX_DISCOVERY_QUESTIONS,
    }
    return json.dumps(known, ensure_ascii=False)


def append_history(from_number: str, user_text: str, assistant_reply: str) -> list[dict]:
    now = datetime.now(timezone.utc).isoformat()
    with STATE_LOCK:
        history = CONVERSATIONS.get(from_number, [])
        history.append({"role": "user", "content": user_text, "timestamp": now})
        history.append({"role": "assistant", "content": assistant_reply, "timestamp": now})
        history = history[-MAX_HISTORY_TURNS:]
        CONVERSATIONS[from_number] = history
        prune_users_unlocked()
        return [dict(turn) for turn in history]


def call_groq_messages(messages: list[dict], temperature: float = 0.25) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b"),
        "messages": messages,
        "temperature": temperature,
    }
    data = post_json(url, headers, payload, "Groq")
    return data["choices"][0]["message"]["content"].strip()


def call_gemini_prompt(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    models = [os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen"), "gemini-3.5-flash-lite"]
    models = list(dict.fromkeys(models))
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
    lead_state = get_lead_state_summary(from_number, history)
    system_block = (
        f"{SYSTEM_PROMPT}\n\n"
        f"LEAD_STATE (already captured for this prospect):\n{lead_state}\n\n"
        f"KNOWLEDGE:\n{knowledge}"
    )
    chat_messages = [{"role": "system", "content": system_block}]
    for item in history[:-1]:
        if item.get("role") in ("user", "assistant") and item.get("content"):
            chat_messages.append({"role": item["role"], "content": item["content"]})
    chat_messages.append({"role": "user", "content": user_text})

    try:
        return call_groq_messages(chat_messages, temperature=0.25), "groq"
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
        for k in [
            "human",
            "agent",
            "representative",
            "call me",
            "complaint",
            "refund",
            "scam",
            "urgent",
            "privacy",
            "confidential",
            "nda",
            "contract",
        ]
    )
    phrase_escalation = (
        "confirm with our customer support team" in reply.lower()
        or keyword_escalation
    )

    convo_text = "\n".join(f"{h.get('role', 'unknown')}: {h.get('content', '')}" for h in history[-8:])
    prompt = f"{EXTRACTION_PROMPT}\n\nCONVERSATION:\n{convo_text}"

    extracted = {
        "need": None,
        "current_process": None,
        "budget": None,
        "deadline": None,
        "needs_human_followup": phrase_escalation,
        "escalation_reason": "Escalation keyword or support handoff phrase detected" if phrase_escalation else None,
    }

    try:
        extraction_messages = [
            {"role": "system", "content": "Return strict JSON only. No markdown fences."},
            {"role": "user", "content": prompt},
        ]
        try:
            raw = call_groq_messages(extraction_messages, temperature=0.0)
        except Exception as groq_exc:
            app.logger.warning("Groq lead extraction failed for %s: %s", from_number, groq_exc)
            raw = call_gemini_prompt("Return strict JSON only. No markdown fences.\n\n" + prompt)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
            cleaned = "\n".join(lines).strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            for key in ["need", "current_process", "budget", "deadline"]:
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


def send_email(to: str, subject: str, body: str) -> bool:
    if not EMAIL_USER or not EMAIL_PASS:
        app.logger.info("Email skipped (EMAIL_USER or EMAIL_PASS not set) for recipient %s", to)
        return False
    if not to:
        app.logger.warning("Email skipped (recipient address is empty)")
        return False

    msg = EmailMessage()
    msg["From"] = EMAIL_USER
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
        server.login(EMAIL_USER, EMAIL_PASS)
        server.send_message(msg)
    return True


def notify_escalation(
    from_number: str,
    user_text: str,
    reply: str,
    provider: str,
    lead: dict,
    history: list[dict],
) -> None:
    app.logger.warning(
        "ESCALATION_ALERT | phone=%s | provider=%s | reason=%s | need=%s | process=%s | budget=%s | deadline=%s | latest_msg=%s | reply=%s",
        from_number,
        provider,
        lead.get("escalation_reason") or "Needs human follow-up",
        lead.get("need") or "Not provided",
        lead.get("current_process") or "Not provided",
        lead.get("budget") or "Not provided",
        lead.get("deadline") or "Not provided",
        user_text,
        reply,
    )

    recent_lines = "\n".join(
        f"[{h.get('timestamp', '')}] {h.get('role', '').upper()}: {h.get('content', '')}"
        for h in history[-8:]
    )
    subject = f"[Aonters Global Escalation] WhatsApp Follow-Up Needed ({from_number})"
    body = (
        "A WhatsApp conversation requires follow-up from the Aonters Global customer support team.\n\n"
        f"Customer WhatsApp: {from_number}\n"
        f"AI Provider: {provider}\n"
        f"Escalation Reason: {lead.get('escalation_reason') or 'Needs human follow-up'}\n"
        f"Need: {lead.get('need') or 'Not provided'}\n"
        f"Current Process: {lead.get('current_process') or 'Not provided'}\n"
        f"Budget: {lead.get('budget') or 'Not provided'}\n"
        f"Deadline: {lead.get('deadline') or 'Not provided'}\n\n"
        f"Latest Customer Message:\n{user_text}\n\n"
        f"Bot Reply Sent:\n{reply}\n\n"
        f"Recent Conversation:\n{recent_lines}\n"
    )

    try:
        if send_email(ALERT_TO_EMAIL, subject, body):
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
    should_alert = False

    with STATE_LOCK:
        existing = LEADS.get(
            from_number,
            {
                "phone": from_number,
                "created_at": now,
                "need": None,
                "current_process": None,
                "budget": None,
                "deadline": None,
                "needs_human_followup": False,
                "escalation_reason": None,
                "escalation_alerted": False,
                "status": "open",
            },
        )
        previous_reason = existing.get("escalation_reason")
        for field in ["need", "current_process", "budget", "deadline"]:
            if details.get(field):
                existing[field] = details[field]

        if details.get("needs_human_followup"):
            existing["needs_human_followup"] = True
        if details.get("escalation_reason"):
            existing["escalation_reason"] = details["escalation_reason"]

        if existing.get("needs_human_followup") and (
            not existing.get("escalation_alerted")
            or (details.get("escalation_reason") and details.get("escalation_reason") != previous_reason)
        ):
            should_alert = True
            existing["escalation_alerted"] = True

        existing["updated_at"] = now
        existing["last_user_message"] = user_text
        existing["last_assistant_reply"] = reply
        existing["last_provider"] = provider
        LEADS[from_number] = existing
        prune_users_unlocked()
        lead_snapshot = dict(existing)

    if should_alert:
        notify_escalation(from_number, user_text, reply, provider, lead_snapshot, history)

    return lead_snapshot


def send_whatsapp_text(to_number: str, body: str) -> bool:
    if not WHATSAPP_TOKEN or not PHONE_NUMBER_ID:
        app.logger.error("Missing WHATSAPP_TOKEN or PHONE_NUMBER_ID; cannot send WhatsApp reply.")
        return False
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
    return True


def broadcast_update_task(phones: list[str], message: str) -> None:
    sent = 0
    failed = 0
    for phone in phones:
        try:
            if send_whatsapp_text(phone, message):
                sent += 1
            else:
                failed += 1
        except Exception as exc:
            failed += 1
            app.logger.warning("Broadcast failed for recipient ending %s: %s", phone[-4:], exc)
    app.logger.info("Broadcast API submissions: %s successful, %s failed", sent, failed)


def process_message(msg: dict) -> None:
    sender = msg.get("from")
    if not sender:
        return
    with STATE_LOCK:
        sender_lock = USER_LOCKS.setdefault(sender, Lock())
    with sender_lock:
        _process_message(msg)


def _process_message(msg: dict) -> None:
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


@app.route("/", methods=["GET"])
def home():
    return "Aonters Global WhatsApp Bot is running!", 200


@app.route("/webhook", methods=["GET"])
def verify():
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge")
    if VERIFY_TOKEN and mode == "subscribe" and token and hmac.compare_digest(token, VERIFY_TOKEN):
        return challenge or "", 200
    return "Verification failed", 403


def valid_meta_signature(raw_body: bytes, signature_header: str) -> bool:
    if not META_APP_SECRET or not signature_header:
        return False
    expected = "sha256=" + hmac.new(
        META_APP_SECRET.encode("utf-8"), raw_body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(signature_header, expected)


@app.route("/webhook", methods=["POST"])
def webhook():
    if not valid_meta_signature(
        request.get_data(),
        request.headers.get("X-Hub-Signature-256", ""),
    ):
        app.logger.warning("Rejected webhook with missing/invalid Meta signature.")
        return jsonify({"error": "Invalid webhook signature"}), 401

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON payload"}), 400
    try:
        for entry in data.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                for msg in value.get("messages", []):
                    WORKER_POOL.submit(process_message, msg)
    except Exception as exc:
        app.logger.exception("Error queuing WhatsApp webhook: %s", exc)

    return jsonify({"status": "ok"}), 200


@app.route("/send-update", methods=["POST"])
def send_update():
    auth_header = request.headers.get("Authorization", "")
    expected_auth = f"Bearer {ADMIN_API_TOKEN}"
    if not ADMIN_API_TOKEN or not hmac.compare_digest(auth_header, expected_auth):
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    message = str(data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message is required"}), 400

    phones = data.get("phones")
    if not isinstance(phones, list) or not phones:
        return jsonify({"error": "Provide a non-empty 'phones' array of opted-in recipients."}), 400

    normalized_phones = []
    for value in phones:
        phone = str(value).strip()
        if not phone.isdigit() or not (8 <= len(phone) <= 15):
            return jsonify({"error": "Each phone must contain 8 to 15 digits."}), 400
        if phone not in normalized_phones:
            normalized_phones.append(phone)

    WORKER_POOL.submit(broadcast_update_task, normalized_phones, message)
    return jsonify({"status": "queued", "recipient_count": len(normalized_phones)}), 202


if __name__ == "__main__":
    if not VERIFY_TOKEN:
        app.logger.warning("VERIFY_TOKEN is not configured; webhook verification will fail.")
    if not META_APP_SECRET:
        app.logger.warning("META_APP_SECRET is not configured; signed webhook requests will be rejected.")
    if not ADMIN_API_TOKEN:
        app.logger.warning("ADMIN_API_TOKEN is not configured; /send-update is disabled.")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))