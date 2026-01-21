import os
import streamlit as st
import chromadb
from pypdf import PdfReader
from google import genai
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Lecture-Saver 3000", page_icon="📚")
st.title("📚 Lecture-Saver 3000")
st.caption("Upload your course PDFs and chat with them!")

with st.sidebar:
    st.header("Configuration")
    if st.button("Reset Chat", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    api_key = st.text_input("Google API Key", type="password")
    if api_key:
        st.success("API Key set!")

    st.subheader("RAG Settings")
    chunk_size = st.number_input("Chunk Size", min_value=100, max_value=2000, value=500, step=50)
    chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=100, step=10)
    top_k = st.number_input("Top-K Chunks", min_value=1, max_value=10, value=3, step=1)

    st.subheader("Model Settings")
    llm_model_name = st.text_input("LLM Model", value="gemini-2.5-flash")


if "chroma_client" not in st.session_state:
    st.session_state.chroma_client = chromadb.Client()
    st.session_state.collection = st.session_state.chroma_client.get_or_create_collection(name="academic_kb")
    st.session_state.indexed = False
    st.session_state.messages = []
    st.session_state.chunk_count = 0


@st.cache_resource(show_spinner=False)
def load_embedding_model():
    model_path = "./models/bge-base-en-v1.5"
    if os.path.exists(model_path):
        return SentenceTransformer(model_path)
    else:
        model = SentenceTransformer('BAAI/bge-base-en-v1.5')
        model.save(model_path)
        return model


def get_embedding(text):
    embed_model = load_embedding_model()
    vector = embed_model.encode(text)
    return vector.tolist()


def load_pdf(file):
    documents = []
    reader = PdfReader(file)
    filename = file.name

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            documents.append({
                "text": text,
                "source": filename,
                "page": page_num
            })
    return documents


def load_txt(file):
    documents = []
    filename = file.name
    text = file.read().decode("utf-8", errors="ignore")

    if text and text.strip():
        documents.append({
            "text": text,
            "source": filename,
            "page": 1
        })
    return documents


def recursive_character_split(text, chunk_size=500, chunk_overlap=100, separators=None):
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(text, seps):
        if not text:
            return []

        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []

        for i, sep in enumerate(seps):
            if sep == "":
                result = []
                for j in range(0, len(text), chunk_size - chunk_overlap):
                    chunk = text[j:j + chunk_size]
                    if chunk.strip():
                        result.append(chunk.strip())
                return result

            if sep in text:
                splits = text.split(sep)
                result = []
                current_chunk = ""

                for split in splits:
                    test_chunk = current_chunk + (sep if current_chunk else "") + split

                    if len(test_chunk) <= chunk_size:
                        current_chunk = test_chunk
                    else:
                        if current_chunk.strip():
                            result.append(current_chunk.strip())

                        if result and chunk_overlap > 0:
                            overlap_text = result[-1][-chunk_overlap:]
                            current_chunk = overlap_text + sep + split
                        else:
                            current_chunk = split

                        if len(current_chunk) > chunk_size:
                            sub_chunks = split_text(current_chunk, seps[i+1:])
                            result.extend(sub_chunks[:-1] if sub_chunks else [])
                            current_chunk = sub_chunks[-1] if sub_chunks else ""

                if current_chunk.strip():
                    result.append(current_chunk.strip())

                return result

        return [text.strip()] if text.strip() else []

    return split_text(text, separators)


def chunk_documents(documents, chunk_size=500, chunk_overlap=100):
    all_chunks = []

    for doc in documents:
        text_chunks = recursive_character_split(
            doc["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for chunk_text in text_chunks:
            all_chunks.append({
                "text": chunk_text,
                "source": doc["source"],
                "page": doc["page"]
            })

    return all_chunks


def index_chunks(chunks):
    collection = st.session_state.collection
    current_count = st.session_state.chunk_count

    ids = [f"chunk_{current_count + i}" for i in range(len(chunks))]
    texts = [chunk["text"] for chunk in chunks]
    embeddings = [get_embedding(text) for text in texts]
    metadatas = [{"source": chunk["source"], "page": chunk["page"]} for chunk in chunks]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas
    )

    st.session_state.chunk_count += len(chunks)
    return len(chunks)


def retrieve_documents(query, n_results=3):
    collection = st.session_state.collection
    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas"]
    )

    retrieved = []
    for i in range(len(results['documents'][0])):
        retrieved.append({
            "text": results['documents'][0][i],
            "source": results['metadatas'][0][i]['source'],
            "page": results['metadatas'][0][i]['page']
        })

    return retrieved


def format_context(retrieved_docs):
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        context_parts.append(f"[Source {i}: {doc['source']}, Page {doc['page']}]\n{doc['text']}")
    return "\n\n".join(context_parts)


def format_citations(retrieved_docs):
    seen = set()
    citations = []

    for doc in retrieved_docs:
        key = (doc['source'], doc['page'])
        if key not in seen:
            seen.add(key)
            citations.append(f"{doc['source']} (Page {doc['page']})")

    return citations


def generate_answer(query, retrieved_docs, model_name, api_key_val):
    client = genai.Client(api_key=api_key_val)
    context = format_context(retrieved_docs)

    prompt = f"""You are a helpful University Tutor assistant. Your role is to help students
understand their course material by providing clear, accurate explanations.

IMPORTANT RULES:
1. ONLY use the information provided in the CONTEXT below to answer the question.
2. If the answer is not in the context, say "I don't have enough information in the course materials to answer this question."
3. Do NOT make up information or use knowledge outside the provided context.
4. Provide clear, educational explanations suitable for a student.

CONTEXT:
{context}

STUDENT'S QUESTION:
{query}

Please provide a helpful, accurate answer based solely on the context above:"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt
    )
    return response.text


st.header("📁 Upload Documents")
uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    if st.button("Process Documents", type="primary"):
        with st.spinner("Processing documents..."):
            total_chunks = 0
            for file in uploaded_files:
                if file.name.lower().endswith(".pdf"):
                    documents = load_pdf(file)
                    st.write(f"📄 {file.name}: {len(documents)} pages")
                else:
                    documents = load_txt(file)
                    st.write(f"📄 {file.name}: 1 text file")

                chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

                num_chunks = index_chunks(chunks)
                total_chunks += num_chunks

            st.session_state.indexed = True
            st.success(f"✅ Indexed {total_chunks} chunks from {len(uploaded_files)} file(s)!")

st.header("💬 Chat with your Documents")

if not st.session_state.indexed:
    st.info("Please upload and process PDF files first.")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        if not api_key:
            st.error("Please enter your Google API Key in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    retrieved_docs = retrieve_documents(prompt, n_results=top_k)

                    answer = generate_answer(prompt, retrieved_docs, llm_model_name, api_key)

                    citations = format_citations(retrieved_docs)

                    full_response = f"{answer}\n\n---\n**🔍 Sources:**\n"
                    for i, citation in enumerate(citations, 1):
                        full_response += f"\n{i}. {citation}"

                    st.markdown(full_response)

                    st.session_state.messages.append({"role": "assistant", "content": full_response})
