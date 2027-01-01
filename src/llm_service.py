# FEATURE 9: Talk to an LLM — Gemini or Groq, chosen in the .env file.

import os  # Reads environment variables

from dotenv import load_dotenv  # Loads the .env file into environment variables
from google import genai  # Google's Gemini SDK
from groq import Groq  # Groq's SDK

load_dotenv()  # Read .env once, when this file is imported


class LLMService:  # One simple generate() method, whichever provider is used

    def __init__(self, provider=None):  # provider can be passed in (from the UI) or read from .env
        self.provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()  # "groq" or "gemini"

        if self.provider == "groq":  # Groq setup
            self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # Model name from .env, or a default
            self.client = Groq(  # Create the Groq client
                api_key=os.getenv("GROQ_API_KEY"),  # Secret key from .env
                timeout=30,  # Give up after 30 seconds
                max_retries=0,  # Fail fast instead of silently retrying
            )
        elif self.provider == "gemini":  # Gemini setup
            self.model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")  # Model name from .env, or a default
            self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))  # Secret key from .env
        else:  # Anything else is a mistake in .env
            raise ValueError(f"Unsupported provider: {self.provider}")  # Stop with a clear message

    def generate(self, system_prompt: str, user_prompt: str) -> str:  # Sends the prompts, returns the reply text
        if self.provider == "groq":  # Groq uses the "chat completions" format
            response = self.client.chat.completions.create(  # Send the request
                model=self.model,  # Which model
                messages=[  # The conversation
                    {"role": "system", "content": system_prompt},  # Rules for the model
                    {"role": "user", "content": user_prompt},  # The actual request
                ],
            )
            return response.choices[0].message.content or ""  # The reply text ("" if empty)

        response = self.client.interactions.create(  # Gemini's request format
            model=self.model,  # Which model
            system_instruction=system_prompt,  # Rules for the model
            input=user_prompt,  # The actual request
        )
        return response.output_text or ""  # The reply text ("" if empty)
