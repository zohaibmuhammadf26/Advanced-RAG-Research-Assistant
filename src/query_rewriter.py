# FEATURE 8: Rewrite ambiguous questions into clear, standalone search queries.

SYSTEM_PROMPT = """You rewrite questions for a research-paper search engine.

If the question is ambiguous (it uses words like "it", "they", "this method", "that paper",
or it is vague or depends on the earlier conversation), rewrite it as ONE clear, standalone
question, using the conversation to fill in what is missing.

If the question is already clear, return it unchanged.

Reply with the question only: no explanation, no quotes, no prefix."""  # The rules the LLM must follow


class QueryRewriter:  # Uses the LLM to turn "What about its results?" into "What are the results of BERT?"

    def __init__(self, llm_service):  # Receives the LLM service (Gemini or Groq)
        self.llm_service = llm_service  # Used to send the rewrite request

    def rewrite(self, question: str, chat_history: list[dict]) -> str:  # Returns the rewritten question
        recent = chat_history[-6:]  # Only the last 6 messages (3 question/answer pairs) are needed for context
        history_text = "\n".join(  # Format the conversation as plain text
            f"{message['role'].upper()}: {message['content'][:500]}"  # e.g. "USER: What is BERT?" (long answers cut at 500 characters)
            for message in recent  # For each recent message
        ) or "(no earlier conversation)"  # Shown when this is the first question

        user_prompt = (  # What we send to the LLM
            f"CONVERSATION SO FAR:\n{history_text}\n\n"  # The context
            f"QUESTION TO REWRITE:\n{question}"  # The question to fix
        )

        try:  # The LLM call can fail (network, API key, rate limit)
            rewritten = self.llm_service.generate(SYSTEM_PROMPT, user_prompt).strip()  # Ask the LLM, remove extra spaces
        except Exception:  # Any failure
            return question  # Fall back to the original question so search still works

        return rewritten or question  # If the LLM returned nothing, keep the original
