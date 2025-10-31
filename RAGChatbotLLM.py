import streamlit as st
import tempfile
import os
# We only import the *lightest* libraries at the top
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# We will import the heavy libraries *inside* the functions

# --- UI Configuration ---
st.set_page_config(
    page_title="DocQuery Pro 🤖",
    page_icon="⚡",
    layout="wide",
)

# Apply the custom Black and Orange theme
st.markdown("""
<style>
    /* Main background color */
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }
    /* Sidebar styling */
    .css-1d391kg { /* This class might change with Streamlit updates */
        background-color: #1a1a1a;
    }
    .st-emotion-cache-16txtl3 { /* More robust sidebar selector */
        background-color: #1a1a1a;
    }
    /* Text input styling */
    .stTextInput > div > div > input {
        background-color: #333333;
        color: #FFFFFF;
        border-radius: 5px;
    }
    /* Button styling */
    .stButton > button {
        background-color: #FF4500; /* OrangeRed */
        color: #FFFFFF;
        border: none;
        border-radius: 5px;
        padding: 10px 20px;
    }
    .stButton > button:hover {
        background-color: #FF6347; /* Tomato */
    }
    /* File uploader styling */
    .stFileUploader > div > button {
        background-color: #333333;
        color: #FFFFFF;
    }
    /* Headers and titles */
    h1, h2, h3, h4, h5, h6 {
        color: #FF4500;
    }
    /* Expander styling */
    .st-expander, .st-expander > div {
        border-color: #FF4500 !important;
        background-color: #1a1a1a;
    }
    .st-expander header {
        color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)


# --- Core Functions ---

@st.cache_resource
def load_embeddings_model():
    """
    Loads the sentence transformer model.
    The slow import is *inside* this function.
    """
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def process_and_store_document(uploaded_file):
    """Loads, splits, and creates a vector store from an uploaded document."""
    from langchain_community.vectorstores import FAISS

    if uploaded_file is None:
        return None

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    if tmp_file_path.endswith(".pdf"):
        loader = PyPDFLoader(tmp_file_path)
    else:
        loader = TextLoader(tmp_file_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)

    embeddings = load_embeddings_model()
    
    db = FAISS.from_documents(docs, embeddings)
    os.remove(tmp_file_path)
    return db

def format_docs(docs):
    """A helper function to combine document chunks into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

# --- Main Application Logic ---

st.title("⚡ DocQuery Pro: Now with an LLM Brain!")
st.markdown("This app now uses Groq and Llama 3 to give you clear answers from your documents.")

# --- Sidebar ---
with st.sidebar:
    st.header("1. Upload Your Source")
    uploaded_file = st.file_uploader(
        "Upload a .pdf or .txt file",
        type=["pdf", "txt"],
        help="The app will process this file to find answers to your questions."
    )

    st.header("2. Enter Your API Key")
    # NEW: Get the Groq API key from the user
    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your FREE key from console.groq.com"
    )

    if uploaded_file and not groq_api_key:
        st.warning("Please enter your Groq API key to continue.")

    if uploaded_file and groq_api_key:
        with st.spinner("Processing document... This may take a moment."):
            st.session_state.vector_store = process_and_store_document(uploaded_file)
        st.success(f"✅ Document '{uploaded_file.name}' processed successfully!")


# --- Main Q&A Area ---
st.header("3. Ask a Question")

# Check if all conditions are met to proceed
if 'vector_store' not in st.session_state or st.session_state.vector_store is None:
    st.warning("Please upload a document in the sidebar to get started.")
elif not groq_api_key:
    st.warning("Please enter your Groq API key in the sidebar.")
else:
    # Set the API key for LangChain to use
    os.environ["GROQ_API_KEY"] = groq_api_key

    # Get the user's question
    user_query = st.text_input(
        "Enter your question here:",
        placeholder="e.g., What are the main findings of the report?",
        label_visibility="collapsed"
    )

    if user_query:
        # --- THIS IS THE NEW RAG LOGIC ---
        try:
            # 1. Import the new libraries (lazy loading)
            from langchain_groq import ChatGroq
            from langchain.prompts import ChatPromptTemplate
            from langchain.schema.output_parser import StrOutputParser
            from langchain.schema.runnable import RunnablePassthrough

            # 2. Define the LLM
            llm = ChatGroq(model_name="llama3-8b-8192")

            # 3. Define the Prompt Template
            # This is the "instruction" for the LLM
            prompt_template = """
            You are an assistant for question-answering tasks.
            Answer the user's question based *only* on the provided context.
            If the answer is not in the context, say "I don't know".
            Do not make up information.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
            prompt = ChatPromptTemplate.from_template(prompt_template)

            # 4. Get the retriever
            retriever = st.session_state.vector_store.as_retriever(search_kwargs={'k': 3})

            # 5. Build the RAG Chain using LCEL (LangChain Expression Language)
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            # 6. Run the chain and show the answer
            with st.spinner("⚡ Asking the LLM... (This will be fast!)"):
                answer = rag_chain.invoke(user_query)
                st.subheader("Answer:")
                st.write(answer)
                
                # We can also get the docs *again* just to show the user
                with st.expander("Show Retrieved Sources"):
                    retrieved_docs = retriever.invoke(user_query)
                    for i, doc in enumerate(retrieved_docs):
                        st.write(f"**Source Chunk {i+1}** (from page {doc.metadata.get('page', 'N/A')})")
                        st.write(doc.page_content)
        
        except Exception as e:
            st.error(f"An error occurred: {e}")
            if "Incorrect API key" in str(e):
                st.error("Please check your Groq API key in the sidebar.")
