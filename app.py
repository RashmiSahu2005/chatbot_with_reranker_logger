import streamlit as st
import requests
import os
import uuid
import time

BACKEND_URL = "http://127.0.0.1:8000"

# --- Page Configuration ---
st.set_page_config(page_title="Apmosys Onboarding Bot", page_icon="🏢", layout="wide")

# --- Custom Styling ---
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; }
    .reranker-badge-on {
        background: linear-gradient(90deg, #00b09b, #96c93d);
        color: white; padding: 4px 12px; border-radius: 20px;
        font-weight: bold; font-size: 0.85em;
    }
    .reranker-badge-off {
        background: #888; color: white; padding: 4px 12px;
        border-radius: 20px; font-weight: bold; font-size: 0.85em;
    }
    .compare-box {
        background: #f8f9fa; border-radius: 12px; padding: 1rem;
        border: 1px solid #dee2e6; margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header & Logo ---
col1, col2 = st.columns([1, 6])
with col1:
    st.markdown("<div style='margin-top: 25px;'></div>", unsafe_allow_html=True)
    if os.path.exists("logo.png"):
        st.image("logo.png", width=80)
with col2:
    st.title("Apmosys Assistant")
    st.caption("Your AI Onboarding Guide for the Gen AI Role")

st.divider()

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Controls")

    # ---- Reranker Toggle ----
    st.subheader("🔀 Reranking")
    use_reranker = st.toggle(
        "Enable Reranker",
        value=True,
        help="When ON: Retrieved documents are re-scored by a Cross-Encoder (flashrank) to improve answer precision. When OFF: Raw vector search results are used directly."
    )
    if use_reranker:
        st.markdown('<span class="reranker-badge-on">✅ Reranker ON</span>', unsafe_allow_html=True)
        st.caption("Cross-Encoder (flashrank) is active — answers are more precise.")
    else:
        st.markdown('<span class="reranker-badge-off">⬜ Reranker OFF</span>', unsafe_allow_html=True)
        st.caption("Using raw vector search only — faster, less precise.")

    # ---- Compare Mode ----
    st.divider()
    st.subheader("⚖️ Compare Mode")
    compare_mode = st.toggle(
        "Compare Reranked vs Raw",
        value=False,
        help="Ask the same question twice — once with reranking ON and once OFF — and see both answers side by side."
    )
    if compare_mode:
        st.info("Both answers will be shown side-by-side for comparison.")

    st.divider()
    # ---- Document Upload ----
    st.header("📁 Knowledge Base")
    uploaded_file = st.file_uploader("Upload Training Material (PDF, CSV, XLSX)", type=["pdf", "csv", "xlsx"])
    if st.button("Process Document", type="primary"):
        if uploaded_file is not None:
            with st.spinner("Embedding document..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                try:
                    response = requests.post(f"{BACKEND_URL}/upload", files=files)
                    if response.status_code == 200:
                        st.success("✅ Document embedded successfully!")
                    else:
                        st.error("Failed to process document.")
                except:
                    st.error("Backend server is offline.")
        else:
            st.warning("Please attach a file first.")

# --- Session State ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Welcome to Apmosys! I am your Gen AI Onboarding Assistant. How can I help you today?"}]

# --- Helper ---
def get_answer(question: str, session_id: str, reranker: bool) -> str:
    res = requests.post(
        f"{BACKEND_URL}/query",
        params={"question": question, "session_id": session_id, "use_reranker": str(reranker).lower()}
    )
    if res.status_code == 200:
        return res.json().get("answer", "I couldn't find an answer.")
    return "Error from backend."

def stream_text(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.04)

# --- Chat History ---
for message in st.session_state.messages:
    avatar = "logo.png" if message["role"] == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        if "reranked_answer" in message:
            # This was a compare-mode message
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**✅ With Reranking (ON)**")
                st.markdown(f'<div class="compare-box">{message["reranked_answer"]}</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown("**⬜ Without Reranking (OFF)**")
                st.markdown(f'<div class="compare-box">{message["raw_answer"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(message["content"])

# --- User Input ---
if prompt := st.chat_input("E.g., What are my responsibilities for week 1?"):

    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Fetch and display AI response
    with st.chat_message("assistant", avatar="logo.png"):
        try:
            if compare_mode:
                with st.spinner("Running both pipelines for comparison... (this takes ~10s)"):
                    compare_res = requests.post(
                        f"{BACKEND_URL}/compare",
                        params={"question": prompt}
                    ).json()

                reranked_chunks = compare_res.get("reranked_chunks", [])
                raw_chunks = compare_res.get("raw_chunks", [])
                reranked_answer = compare_res.get("reranked_answer", "No answer.")
                raw_answer = compare_res.get("raw_answer", "No answer.")

                col_a, col_b = st.columns(2)

                with col_a:
                    st.markdown("### ✅ With Reranker ON")
                    st.success(f"**Answer:**\n\n{reranked_answer}")
                    with st.expander("📄 Retrieved Chunks (ranked by relevance)"):
                        for chunk in reranked_chunks:
                            st.markdown(f"**#{chunk['rank']} — {chunk['source']}**")
                            st.caption(chunk["content"])
                            st.divider()

                with col_b:
                    st.markdown("### ⬜ Without Reranker (Raw Vector Search)")
                    st.info(f"**Answer:**\n\n{raw_answer}")
                    with st.expander("📄 Retrieved Chunks (raw vector order)"):
                        for chunk in raw_chunks:
                            st.markdown(f"**#{chunk['rank']} — {chunk['source']}**")
                            st.caption(chunk["content"])
                            st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "reranked_answer": reranked_answer,
                    "raw_answer": raw_answer
                })

            else:
                # Normal single-answer mode
                with st.spinner("Searching knowledge base..."):
                    answer = get_answer(prompt, st.session_state.session_id, reranker=use_reranker)
                badge = "✅ Reranker ON" if use_reranker else "⬜ Reranker OFF"
                st.caption(badge)
                st.write_stream(stream_text(answer))
                st.session_state.messages.append({"role": "assistant", "content": answer})

        except requests.exceptions.ConnectionError:
            st.error("Backend server is unreachable. Make sure `uvicorn src.main:app` is running.")
        except Exception as e:
            st.error(f"An unexpected error occurred: {str(e)}")