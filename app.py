import streamlit as st
from rag import ask_question

st.set_page_config(
    page_title="Enterprise Sales Copilot",
    page_icon="📊"
)

st.title("Enterprise Sales Copilot")
st.caption("Amazon Bedrock | RAG | AWS")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if st.sidebar.button("New Chat"):
    st.session_state.messages = []
    st.session_state.session_id = None
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if question := st.chat_input("Ask about sales..."):

    st.chat_message("user").write(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("assistant"):

        with st.spinner("Searching knowledge base..."):

            result = ask_question(
                question,
                st.session_state.session_id
            )

        st.session_state.session_id = result["session_id"]

        sources = ", ".join(result["sources"])
        content = result["answer"] + f"\n\nSources: {sources or 'None returned'}"
        content += f"\n\nLatency: {result['latency']} seconds"

        st.write(content)

        st.session_state.messages.append({
            "role": "assistant",
            "content": content
        })