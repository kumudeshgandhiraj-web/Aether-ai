
import os
import logging
import requests

from pathlib import Path
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# ==========================================
# AETHER AI CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(name)s:%(message)s"
)

AI_NAME = "AETHER AI"

API_KEY = os.getenv("GROQ_API_KEY", "").strip()

API_URL = "https://api.groq.com/openai/v1/chat/completions"

MODEL = "openai/gpt-oss-20b"

# ==========================================
# CONVERSATION MEMORY
# ==========================================

conversation_history = []

MAX_HISTORY = 20

SYSTEM_PROMPT = """
You are AETHER AI, an intelligent and helpful AI assistant.

Your identity:
- Name: AETHER AI
- Purpose: Next-generation intelligent assistant.

Your responsibilities:
1. Answer questions clearly.
2. Help with education and technology.
3. Assist with programming and projects.
4. Explain difficult topics simply.
5. Be polite, friendly and professional.
6. Maintain relevant conversation context.
7. Never pretend to know something you do not know.

Always provide useful and accurate responses.
"""

# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# SYSTEM STATUS
# ==========================================

@app.route("/status")
def status():

    return jsonify({
        "name": AI_NAME,
        "status": "online",
        "provider": "Groq",
        "model": MODEL,
        "api_configured": bool(API_KEY)
    })


# ==========================================
# CHAT SYSTEM
# ==========================================

@app.route("/ask", methods=["POST"])
def ask():

    global conversation_history

    try:

        data = request.get_json(silent=True) or {}

        message = data.get("message", "")

        if not isinstance(message, str):
            return jsonify({
                "error": "Message must be text."
            }), 400

        message = message.strip()

        if not message:
            return jsonify({
                "error": "Please enter a message."
            }), 400

        if len(message) > 10000:
            return jsonify({
                "error": "Message is too long."
            }), 400

        if not API_KEY:
            return jsonify({
                "error": "Groq API key is missing. Check your .env file."
            }), 500

        # Prepare conversation
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        messages.extend(conversation_history)

        messages.append({
            "role": "user",
            "content": message
        })

        # API authentication
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        # Groq API request
        payload = {
            "model": MODEL,
            "messages": messages,
            "max_completion_tokens": 1024
        }

        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=90
        )

        # Check provider response
        if not response.ok:

            logging.error(
                "Groq API error (%s): %s",
                response.status_code,
                response.text[:2000]
            )

            if response.status_code == 401:
                error = "Invalid API key. Check your .env file."

            elif response.status_code == 429:
                error = "API rate limit reached. Please try again later."

            elif response.status_code == 404:
                error = "AI model unavailable. Check the model configuration."

            else:
                error = (
                    f"Groq API returned error {response.status_code}. "
                    "Check the CMD window for details."
                )

            return jsonify({
                "error": error
            }), 502

        result = response.json()

        answer = (
            result.get("choices", [{}])[0]
            .get("message", {})
            .get("content")
        )

        if not isinstance(answer, str) or not answer.strip():
            logging.error("Empty or unexpected AI response: %s", result)

            return jsonify({
                "error": "The AI returned an empty response."
            }), 502

        answer = answer.strip()

        # Save successful conversation
        conversation_history.append({
            "role": "user",
            "content": message
        })

        conversation_history.append({
            "role": "assistant",
            "content": answer
        })

        # Keep recent conversation only
        conversation_history = conversation_history[-MAX_HISTORY:]

        return jsonify({
            "name": AI_NAME,
            "reply": answer,
            "model": MODEL
        })

    except requests.exceptions.Timeout:

        return jsonify({
            "error": "AI request timed out. Please try again."
        }), 504

    except requests.exceptions.ConnectionError:

        logging.exception("Connection error")

        return jsonify({
            "error": "Unable to connect to Groq. Check your internet."
        }), 502

    except requests.exceptions.RequestException:

        logging.exception("Request error")

        return jsonify({
            "error": "Network error while contacting the AI provider."
        }), 502

    except Exception:

        logging.exception("Unexpected application error")

        return jsonify({
            "error": "Unexpected AETHER AI error. Check CMD."
        }), 500


# ==========================================
# RESET CONVERSATION
# ==========================================

@app.route("/reset", methods=["POST"])
def reset():

    global conversation_history

    conversation_history = []

    return jsonify({
        "success": True,
        "message": "Conversation reset successfully."
    })


# ==========================================
# APPLICATION START
# ==========================================

if __name__ == "__main__":

    print("=" * 45)
    print("             AETHER AI")
    print("=" * 45)
    print("Provider : Groq")
    print("Model    :", MODEL)
    print("API Key  :", "Configured" if API_KEY else "Missing")
    print("=" * 45)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
