# llm.py

import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load API key
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

genai.configure(api_key=GOOGLE_API_KEY)

# Initialize Model
model = genai.GenerativeModel('gemini-2.5-flash')


def get_response(user_prompt, document_context="", chat_history=None):
    """
    Gets response from Gemini with optional document context.
    Documents are treated as supplementary material.
    
    Args:
        user_prompt (str): The user's question.
        document_context (str): Retrieved context from documents (optional).
        chat_history (list): List of previous messages as (role, text) tuples.
        
    Returns:
        str: The AI's text response.
    """
    if chat_history is None:
        chat_history = []

    # Build system instruction
    system_instruction = """You are JAYLZ AI, a helpful and conversational AI assistant.

IMPORTANT INSTRUCTIONS:
- Maintain context and remember information from the entire conversation
- If the user has loaded documents, they are provided as reference material in the prompt
- Answer document-related questions using the provided context
- For general questions unrelated to documents, use your general knowledge
- You can combine document information with your general knowledge when appropriate
- Always be helpful, friendly, and conversational
- Remember user preferences, names, and details mentioned in the conversation"""

    # Combine context with user prompt to ensure attention
    final_prompt = user_prompt
    if document_context:
        final_prompt = f"""Context Information:
{document_context}

User Question: {user_prompt}"""

    # Create model with system instruction
    model_with_context = genai.GenerativeModel(
        'gemini-2.5-flash',
        system_instruction=system_instruction
    )

    # Convert chat history to Gemini's format
    gemini_history = []
    for role, text in chat_history:
        gemini_role = "user" if role == "user" else "model"
        gemini_history.append({"role": gemini_role, "parts": [text]})

    # Start chat session with history
    chat_session = model_with_context.start_chat(history=gemini_history)

    try:
        # Send only the user's current message (with context if applied)
        response = chat_session.send_message(final_prompt)
        return response.text
    except Exception as e:
        return f"Error: {str(e)}"