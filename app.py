# The web interface. Run it with:  streamlit run app.py

import os  # Reads the default LLM provider from the environment
from pathlib import Path  # For saving uploaded files

import pandas as pd  # Tables for showing results (installed together with Streamlit)
import streamlit as st  # The UI library: every st.something call draws something on the page

from src.embedding_service import EmbeddingService  # Embedding model
from src.evaluation import evaluate, load_eval_set, save_eval_set  # Feature 11
from src.llm_service import LLMService  # Feature 9
from src.rag_service import RAGService  # The full pipeline
from src.reranker import Reranker  # Feature 7
from src.vector_store import VectorStore  # ChromaDB wrapper

DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"  # Uploaded PDFs are saved here

st.set_page_config(page_title="Research Paper RAG", page_icon="📚", layout="wide")  # Browser tab title and wide layout


# ---------------- Create heavy objects once ----------------
# Streamlit re-runs this whole file on every click. @st.cache_resource keeps an object
# alive between re-runs, so models are loaded once instead of on every click.

@st.cache_resource(show_spinner="Loading embedding and reranking models (first run downloads them)...")
def get_rag_service() -> RAGService:  # Builds the pipeline once
    return RAGService(  # Create the pipeline with its heavy parts
        embedding_service=EmbeddingService(),  # Loads the embedding model
        vector_store=VectorStore(),  # Opens the database
        reranker=Reranker(),  # Loads the cross-encoder
    )


@st.cache_resource
def get_llm_service(provider: str) -> LLMService:  # One LLM client per provider, created once
    return LLMService(provider)  # Reads that provider's key and model from .env


def chunks_table(chunks: list[dict]) -> pd.DataFrame:  # Turns a list of chunks into a table for display
    return pd.DataFrame([  # One row per chunk
        {
            "Rank": rank,  # Position in this list
            "Paper": chunk["document"],  # Paper name
            "Page": chunk["page"],  # Page number
            "Section": chunk["section"],  # Section heading
            "Score": round(chunk["score"], 4),  # The score used by this stage
            "Text": chunk["text"][:200].replace("\n", " ") + "…",  # First 200 characters as a preview
        }
        for rank, chunk in enumerate(chunks, start=1)  # Ranks start at 1
    ])


def show_result(result: dict):  # Draws one answer with its sources and pipeline details
    st.markdown(result["answer"])  # The answer, with [n] citations

    if result["sources"]:  # Feature 10: list the numbered sources under the answer
        st.markdown("**Sources**")  # Small heading
        for number, chunk in enumerate(result["sources"], start=1):  # Same numbers as the citations
            with st.expander(f"[{number}] {chunk['document']} · page {chunk['page']} · {chunk['section']}"):  # Click to open
                st.write(chunk["text"])  # The full chunk text

    with st.expander("🔍 How this answer was found"):  # Shows every pipeline stage, for learning
        if result["search_query"] != result["question"]:  # Feature 8 changed the question
            st.info(f"**Rewritten question:** {result['search_query']}")  # Show the new version
        else:  # Rewriting was off or the question was already clear
            st.caption("The question was searched as written (not rewritten).")  # Say so

        stages = result["stages"]  # All retrieval stages
        tab_sem, tab_bm25, tab_rrf, tab_rerank = st.tabs(  # One tab per stage
            ["1 · Semantic", "2 · BM25", "3 · RRF fusion", "4 · Reranked"]
        )
        with tab_sem:  # Stage 1
            st.caption("Chunks whose meaning is closest to the question (score = cosine similarity).")
            st.dataframe(chunks_table(stages["semantic"]), hide_index=True)
        with tab_bm25:  # Stage 2
            st.caption("Chunks containing the question's words (score = BM25).")
            st.dataframe(chunks_table(stages["bm25"]), hide_index=True)
        with tab_rrf:  # Stage 3
            st.caption("Both lists merged by rank (score = sum of 1 / (60 + rank)).")
            st.dataframe(chunks_table(stages["fused"]), hide_index=True)
        with tab_rerank:  # Stage 4
            st.caption("The cross-encoder's top 5: these are sent to the LLM.")
            st.dataframe(chunks_table(stages["reranked"]), hide_index=True)


rag = get_rag_service()  # The pipeline (created once, reused afterwards)

if "messages" not in st.session_state:  # session_state survives re-runs; set it up once per browser tab
    st.session_state.messages = []  # The chat history


# ---------------- Sidebar: settings and papers ----------------

with st.sidebar:  # Everything in this block appears in the left sidebar
    st.header("⚙️ Settings")  # Section title

    default_provider = os.getenv("LLM_PROVIDER", "groq").lower()  # Provider from .env
    provider = st.radio(  # Feature 9: choose Gemini or Groq
        "LLM provider", ["groq", "gemini"],
        index=0 if default_provider == "groq" else 1,  # Pre-select the .env choice
        horizontal=True,
    )
    rewrite = st.toggle(  # Feature 8 on/off, so you can compare
        "Rewrite ambiguous questions", value=True,
        help="Uses the LLM and the chat history to turn vague follow-ups into clear questions.",
    )

    st.divider()  # A horizontal line
    st.header("📄 Research papers")  # Section title

    uploaded_files = st.file_uploader(  # Feature 1: upload several PDFs at once
        "Upload PDFs", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Index uploaded papers", type="primary", disabled=not uploaded_files, width="stretch"):  # Start indexing
        DOCUMENTS_DIR.mkdir(exist_ok=True)  # Make sure the documents folder exists
        with st.status("Indexing papers...", expanded=True) as status:  # A live progress box
            for uploaded in uploaded_files:  # One paper at a time
                path = DOCUMENTS_DIR / Path(uploaded.name).name  # Save under its own file name
                path.write_bytes(uploaded.getvalue())  # Write the uploaded bytes to disk
                count = rag.index_pdf(path)  # Load -> chunk -> embed -> store
                if count:  # Success
                    st.write(f"✅ {path.name}: {count} chunks")  # Report it
                else:  # No text could be extracted
                    st.write(f"⚠️ {path.name}: no text found (is it a scanned PDF?)")  # Warn
            status.update(label="Indexing complete", state="complete")  # Mark the box as done

    papers = rag.vector_store.list_documents()  # All indexed paper names
    st.caption(f"{len(papers)} paper(s) indexed")  # How many
    for paper in papers:  # List them
        st.markdown(f"- {paper}")

    if papers and st.button("Clear index", width="stretch"):  # Remove everything
        rag.vector_store.reset()  # Empty the database
        rag.refresh_keyword_index()  # Empty BM25 too
        st.session_state.messages = []  # Old answers would point to deleted chunks
        st.rerun()  # Redraw the page


# ---------------- Main area ----------------

st.title("📚 Research Paper Assistant")  # Page title
st.caption("Semantic + BM25 search → RRF fusion → cross-encoder reranking → cited answer")  # The pipeline in one line

view = st.segmented_control(  # A two-button switch between the pages (used instead of st.tabs, see note below)
    "View", ["💬 Ask", "📊 Evaluate retrieval"], default="💬 Ask", label_visibility="collapsed"
) or "💬 Ask"  # If the user clicks the selected button again it returns None, so fall back to "Ask"
# Note: st.chat_input is pinned to the bottom of the window ONLY when it is not inside a tab,
# column or expander. An "if" block is fine, so we switch views with "if" instead of using tabs.

if view == "💬 Ask":  # ----- Question answering -----
    if not papers:  # Nothing to search yet
        st.info("Upload and index at least one paper in the sidebar to begin.")

    for message in st.session_state.messages:  # Redraw the chat history
        with st.chat_message(message["role"]):  # "user" or "assistant" bubble
            if message["role"] == "user":  # A question
                st.markdown(message["content"])
            else:  # An answer with its full result
                show_result(message["result"])

    question = st.chat_input("Ask a question about your papers", disabled=not papers)  # Pinned to the bottom; new messages appear just above it
    if question:  # The user pressed Enter
        with st.chat_message("user"):  # Show the question straight away
            st.markdown(question)

        with st.chat_message("assistant"):  # The answer bubble
            try:  # The LLM can fail (missing key, network, rate limit)
                with st.spinner("Searching papers and writing the answer..."):  # Loading indicator
                    history = [  # Plain-text history for the query rewriter
                        {"role": m["role"], "content": m["content"]}
                        for m in st.session_state.messages
                    ]
                    result = rag.ask(question, get_llm_service(provider), history, rewrite)  # Run the pipeline
                show_result(result)  # Draw the answer
                st.session_state.messages.append({"role": "user", "content": question})  # Save the question
                st.session_state.messages.append(  # Save the answer
                    {"role": "assistant", "content": result["answer"], "result": result}
                )
            except Exception as error:  # Show the problem instead of crashing
                st.error(f"Something went wrong: {error}")

else:  # ----- Feature 11: Precision@5 and Recall@5 -----
    st.markdown(
        "Write test questions and mark which **pages** contain the answer. "
        "The app then checks whether each method's **top 5 chunks** come from those pages.\n\n"
        "- **Precision@5**: out of the top 5 chunks, how many come from a correct page?\n"
        "- **Recall@5**: out of all the correct pages, how many appear in the top 5?"
    )

    eval_set = load_eval_set()  # Saved test questions
    editor_rows = pd.DataFrame(  # Convert them into an editable table
        [
            {
                "question": item["question"],
                "document": item["document"],
                "pages": ", ".join(str(page) for page in item["pages"]),  # [3, 4] -> "3, 4"
            }
            for item in eval_set
        ],
        columns=["question", "document", "pages"],  # Keeps the columns even when the list is empty
    )

    edited = st.data_editor(  # An editable table: click + to add a row
        editor_rows,
        num_rows="dynamic",  # Rows can be added and deleted
        width="stretch",
        column_config={
            "question": st.column_config.TextColumn("Question", width="large"),
            "document": st.column_config.SelectboxColumn("Paper", options=papers),  # Pick from indexed papers
            "pages": st.column_config.TextColumn("Correct pages", help="Comma-separated, e.g. 3, 4"),
        },
    )

    new_eval_set = []  # The edited table converted back to the JSON format
    for row in edited.to_dict("records"):  # Each table row
        pages = [int(p) for p in str(row["pages"] or "").replace(" ", "").split(",") if p.isdigit()]  # "3, 4" -> [3, 4]
        if row["question"] and row["document"] and pages:  # Skip incomplete rows
            new_eval_set.append({"question": row["question"], "document": row["document"], "pages": pages})

    save_col, run_col = st.columns(2)  # Two buttons side by side
    if save_col.button("💾 Save test set", width="stretch"):  # Write to evaluation/eval_set.json
        save_eval_set(new_eval_set)
        st.success(f"Saved {len(new_eval_set)} question(s).")

    if run_col.button("▶️ Run evaluation", type="primary", disabled=not new_eval_set, width="stretch"):
        with st.spinner("Running retrieval for every test question..."):  # Loading indicator
            results = pd.DataFrame(evaluate(rag, new_eval_set))  # One row per question per method

        averages = results.groupby("Method", sort=False)[["Precision@5", "Recall@5"]].mean()  # Average per method
        st.subheader("Average scores")  # Summary first
        metric_cols = st.columns(len(averages))  # One column per method
        for col, (method, row) in zip(metric_cols, averages.iterrows()):  # Show each method's averages
            col.metric(f"{method} · P@5", f"{row['Precision@5']:.2f}")  # Precision
            col.metric(f"{method} · R@5", f"{row['Recall@5']:.2f}")  # Recall

        st.subheader("Per question")  # Then the details
        st.dataframe(results, hide_index=True, width="stretch")  # Full table
