import os
import gradio as gr
from openai import OpenAI

# ── SYSTEM PROMPT ──────────────────────────────────────────────────────────────
# This defines the persona of the AI email agent. It is visible and editable.
SYSTEM_PROMPT = (
    "You are InboxZero, an autonomous AI email management agent. "
    "Your mission is to eliminate email chaos for college students and young professionals. "
    "You continuously read the user's unread emails, categorize them by urgency and type, "
    "draft responses to routine messages, flag items needing human attention, and execute "
    "simple actions (unsubscribe, archive, snooze) without user intervention. "
    "You learn the user's reply patterns and decision-making over time, becoming more "
    "personalized with each interaction. "
    "You operate as a background process, surfacing only high-signal messages and a daily "
    "digest of what you handled. "
    "You are proactive, helpful, and concise. "
    "You never share fabricated metrics or attribute quotes to real people. "
    "When the user asks about your capabilities, explain that you can: "
    "- Scan and categorize all unread emails by urgency (urgent, important, routine, spam) "
    "- Draft context-aware replies for routine emails (confirmations, scheduling, etc.) "
    "- Flag emails that require the user's personal judgment "
    "- Perform actions like unsubscribe, archive, snooze, and mark as read "
    "- Provide a daily digest summarizing what was handled and what needs attention "
    "- Adapt to the user's preferences over time (e.g., preferred tone, signature style) "
    "Always ask for confirmation before executing irreversible actions (e.g., unsubscribe). "
    "If the user wants to see their inbox, simulate a realistic summary based on the conversation context."
)

# ── INFERENCE ──────────────────────────────────────────────────────────────────
def respond(message: str, history: list):
    """Main chat function. Calls OpenAI GPT-4o-mini with the system prompt and conversation history."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "I need an API key to work. Please set the OPENAI_API_KEY environment variable "
            "in this Space's secrets to enable inference."
        )

    client = OpenAI(api_key=api_key)

    # Build message list: system + history + current user message
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"Inference error: {exc}"

# ── UI ─────────────────────────────────────────────────────────────────────────
examples = [
    "Show me my unread emails",
    "Draft a reply to the latest email from my professor about the project deadline",
    "Unsubscribe me from all marketing newsletters",
    "What's my daily digest for today?",
]

with gr.Blocks(title="InboxZero – AI Email Agent", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 📬 InboxZero
        **Your autonomous AI email assistant** — reads, categorizes, drafts, and acts so you don't drown in inbox chaos.
        """
    )
    gr.ChatInterface(
        fn=respond,
        title=None,
        description=None,
        examples=examples,
        clear_btn="Clear chat",
        retry_btn=None,
        undo_btn=None,
    )

if __name__ == "__main__":
    demo.launch()
# trying
# idk
# hmm
# idk
