"""
Company chatbot - answers questions using ONLY the files in the company_info folder.

Choose which AI to use in the .env file:
    AI_PROVIDER=gemini   -> Google Gemini (free tier, key from aistudio.google.com)
    AI_PROVIDER=claude   -> Anthropic Claude (paid, key from console.anthropic.com)

Run it with:   python app.py
Then open:     http://127.0.0.1:5000
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, Response, render_template, request

# Read the settings and API keys from the .env file
load_dotenv()

# ---------- Settings you can change ----------
COMPANY_NAME = "Our Company"          # shown in the chat window and used in the prompt
INFO_FOLDER = Path(__file__).parent / "company_info"
AI_PROVIDER = os.getenv("AI_PROVIDER", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.7-flash,gemini-3.5-flash,gemini-3.5-flash-lite")
CLAUDE_MODEL = "claude-opus-5-5"
# ---------------------------------------------

app = Flask(__name__)


def load_company_info() -> str:
    """Read every .txt and .md file in the company_info folder into one big text."""
    parts = []
    for file in sorted(INFO_FOLDER.glob("*")):
        if file.suffix.lower() in (".txt", ".md"):
            text = file.read_text(encoding="utf-8")
            parts.append(f'<document name="{file.name}">\n{text}\n</document>')
    if not parts:
        raise SystemExit(f"No .txt or .md files found in {INFO_FOLDER}. Add your company info there.")
    print(f"Loaded {len(parts)} file(s) from {INFO_FOLDER.name}/")
    return "\n\n".join(parts)


SYSTEM_PROMPT = f"""You are the friendly customer support assistant for {COMPANY_NAME}.

Answer questions using ONLY the company information inside the <documents> tags below.
- If the answer is in the documents, answer clearly and briefly.
- If the answer is NOT in the documents, say you don't have that information and suggest
  the customer contact the company directly. Never make up prices, policies, or facts.
- Keep a warm, professional tone. Reply in the same language the customer writes in.

<documents>
{load_company_info()}
</documents>"""


# ======================= Google Gemini =======================
def stream_gemini(history):
    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    # Gemini calls the assistant role "model" instead of "assistant"
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]
    # GEMINI_MODEL can list several models separated by commas.
    # If one is busy (503) or out of free quota (429), the next one is tried automatically.
    models = [m.strip() for m in GEMINI_MODEL.split(",") if m.strip()]
    for i, model in enumerate(models):
        is_last = i == len(models) - 1
        sent_text = False
        try:
            stream = client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
            )
            for chunk in stream:
                if chunk.text:
                    sent_text = True
                    yield chunk.text
            return  # success
        except errors.APIError as e:
            if e.code in (429, 503) and not sent_text and not is_last:
                print(f"{model} busy ({e.code}), trying {models[i + 1]}...")
                continue
            if e.code == 429:
                yield "Error: the free limit is used up for now. Please wait a minute and try again."
            elif e.code in (400, 401, 403) and "key" in str(e).lower():
                yield "Error: your Gemini API key is missing or wrong. Check GEMINI_API_KEY in the .env file."
            elif e.code == 503:
                yield "Sorry, Google's AI is very busy right now. Please try again in a moment."
            elif e.code == 404:
                yield f"Error: the model '{model}' was not found. Change GEMINI_MODEL in the .env file."
            else:
                yield f"Error from Gemini ({e.code}): {e.message}"
            return
        except Exception as e:
            yield f"Error: could not reach Gemini ({e})."
            return


# ======================= Anthropic Claude =======================
def stream_claude(history):
    import anthropic

    client = anthropic.Anthropic()
    try:
        with client.beta.messages.stream(
            model=CLAUDE_MODEL,
            max_tokens=4000,
            # The system prompt (with all your documents) is cached, so repeat questions are cheaper.
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=history,
            output_config={"effort": "low"},  # fast, conversational replies
            # If the model declines a request, the API automatically retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            for text in stream.text_stream:
                yield text
            if stream.get_final_message().stop_reason == "refusal":
                yield "\n\nSorry, I can't help with that request."
    except anthropic.AuthenticationError:
        yield "Error: your Claude API key is missing or wrong. Check ANTHROPIC_API_KEY in the .env file."
    except anthropic.RateLimitError:
        yield "Error: too many requests right now. Please wait a moment and try again."
    except anthropic.APIConnectionError:
        yield "Error: could not connect to the AI service. Check your internet connection."
    except anthropic.APIStatusError as e:
        yield f"Error from the AI service ({e.status_code}): {e.message}"


# ======================= Web pages =======================
@app.route("/")
def home():
    return render_template("index.html", company_name=COMPANY_NAME)


@app.route("/chat", methods=["POST"])
def chat():
    # The browser sends the whole conversation so far: [{"role": "user"/"assistant", "content": "..."}]
    history = request.get_json().get("messages", [])
    streamer = stream_claude if AI_PROVIDER == "claude" else stream_gemini
    return Response(streamer(history), mimetype="text/plain")


if __name__ == "__main__":
    print(f"Using AI provider: {AI_PROVIDER}")
    app.run(debug=True)
