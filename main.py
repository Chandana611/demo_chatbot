from fastapi import FastAPI
import os
from pydantic import BaseModel
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from cors_config import add_cors_middleware
from historydb import save_chat, get_chat_history
from utils import (
    load_documents,
    load_documents_as_paragraphs,
    build_index,
    search,
    format_response,
    is_greeting,
    greeting_response,
    fallback_response,
)
from ollama_client import generate_response
import utils

load_dotenv()

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 2.0))
DOCS_PATH            = os.getenv("DOCS_PATH")

# ─────────────────────────────────────────────
# Lifespan
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    if DOCS_PATH and os.path.exists(DOCS_PATH):
        print("Loading documents on startup...")
        paragraphs = load_documents_as_paragraphs(DOCS_PATH)
        build_index(paragraphs)
        print("Documents loaded successfully!")
    else:
        print("Invalid / missing document path (DOCS_PATH) in .env")
    yield

# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(lifespan=lifespan)
add_cors_middleware(app)

# ─────────────────────────────────────────────
# Request schemas
# ─────────────────────────────────────────────
class LoadRequest(BaseModel):
    folder_path: str

class QueryRequest(BaseModel):
    question: str

# ─────────────────────────────────────────────
# Endpoint: POST /load-docs
# ─────────────────────────────────────────────
@app.post("/load-docs")
def load_docs(req: LoadRequest):
    paragraphs = load_documents_as_paragraphs(req.folder_path)
    build_index(paragraphs)
    return {"message": "Documents processed and indexed successfully!"}

# ─────────────────────────────────────────────
# Prompt builder  (FIX: rule 4 now says STOP — do not add anything else)
# ─────────────────────────────────────────────
def build_prompt(context: str, query: str) -> str:
    return f"""You are a strict HR Policy document reader.

RULES — follow exactly:
1. Read the context carefully.
2. Find the lines that directly answer the question.
3. Return ONLY those lines as bullet points (one point per line, start each with "- ").
4. If the context has NO clear answer, respond with EXACTLY ONE LINE:
   - I don't have the answer for your query.
   Then STOP. Do not write anything else.
5. Never use your own knowledge. Never guess. Never explain.
6. Do NOT repeat the fallback line if you already gave a real answer.
7. Do NOT include the word "Context" or restate the question.

FORMAT:
- Use bullet points
- Each point on a new line
- Keep it short and direct
- If a policy name is relevant, put it as the first line (no bullet), then list details below

Context:
{context}

Question: {query}

Answer:"""

# ─────────────────────────────────────────────
# Endpoint: POST /chatbot
# ─────────────────────────────────────────────
@app.post("/chatbot")
def chatbot_query(req: QueryRequest):
    query = req.question

    print("=" * 33)
    print("User Query: ", query)

    if utils.index is None:
        print("Index not loaded")
        return {"message": "Please load the documents."}

    # Step 1: Greeting check
    if is_greeting(query):
        print("Detected: Greeting")
        return {"answer": greeting_response()}

    print("Detected: Normal Query")

    # Step 2: Semantic search
    results, score = search(query)
    print(f"Top Score: {score}")

    # Step 3: Relevance gate
    if not results or score > SIMILARITY_THRESHOLD:
        print("Result: Not relevant → Fallback")
        return {"answer": fallback_response()}

    print("Result: Relevant → Sending to LLM")

    # Step 4: Build context & prompt
    context = "\n".join(results)
    prompt  = build_prompt(context, query)

    # Step 5: LLM call
    answer = generate_response(prompt)
    answer = format_response(answer)

    print("Final Answer: ", answer)
    print("=" * 33)

    save_chat(query, answer, "HR Policies")
    return {"answer": answer}

# ─────────────────────────────────────────────
# Endpoint: GET /history
# ─────────────────────────────────────────────
@app.get("/history")
def get_history():
    data = get_chat_history()
    print("History fetched!")
    return {"history": data}


# # ─────────────────────────────────────────────
# # main.py  —  FastAPI backend for HR Policy Chatbot
# # ─────────────────────────────────────────────

# # FastAPI  : the web framework used to build the REST API
# from fastapi import FastAPI

# # os       : used to read environment variables and check if a folder exists
# import os

# # BaseModel: used to define the shape / schema of incoming JSON request bodies
# from pydantic import BaseModel

# # load_dotenv : reads the .env file and loads its key=value pairs into os.environ
# from dotenv import load_dotenv

# # asynccontextmanager : lets us write the startup/shutdown logic as a single
# #                       async generator function (the modern FastAPI lifespan pattern)
# from contextlib import asynccontextmanager

# # Our own module that handles CORS (Cross-Origin Resource Sharing) setup
# # CORS must be enabled so that the HTML frontend (served from a different origin)
# # is allowed to call this backend API
# from cors_config import add_cors_middleware

# from historydb import save_chat, get_chat_history

# # ── Load .env values into os.environ BEFORE reading them with os.getenv() ──
# # Without this call, DOCS_PATH, SIMILARITY_THRESHOLD, etc. would all be None
# load_dotenv()

# # ── Import individual helper functions from utils.py ──
# # load_documents  : reads all .docx / .pdf files from a folder into one text string
# # build_index     : cleans the text, splits it into chunks, creates embeddings,
# #                   and stores them in a FAISS vector index
# # search          : converts a user query into an embedding and finds the
# #                   most similar chunks in the FAISS index
# # is_greeting     : simple rule-based check — is the user just saying "hi"?
# # greeting_response : returns a fixed friendly reply for greetings
# # fallback_response : returns a fixed "please contact us" reply when no
# #                     relevant answer is found
# from utils import (
#     load_documents,
#     load_documents_as_paragraphs,   # NEW: paragraph-preserving loader
#     build_index,
#     search,
#     format_response,
#     is_greeting,
#     greeting_response,
#     fallback_response
# )

# # generate_response : sends a prompt to the local Ollama LLM and returns
# #                     the model's text reply
# from ollama_client import generate_response

# # Import the whole utils module so we can check utils.index directly.
# # We need this because `index` is a module-level global variable inside utils.py.
# # If we only imported `index` at the top, we'd get a copy of its value at import
# # time (which is None). Accessing utils.index at runtime gives us the live value.
# import utils

# # ─────────────────────────────────────────────
# # Read configuration from .env
# # ─────────────────────────────────────────────

# # SIMILARITY_THRESHOLD : FAISS returns a distance score (lower = more similar).
# # If the best-match score is HIGHER than this threshold, the query is considered
# # irrelevant to the documents and we return the fallback response instead of
# # calling the LLM. Default is 1.5 if the .env value is missing.
# SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 2.0))

# # DOCS_PATH : the folder on disk where the HR policy documents (.docx / .pdf) live.
# # This is read at startup so the index is ready before the first user query arrives.
# DOCS_PATH = os.getenv("DOCS_PATH")

# # ─────────────────────────────────────────────
# # Lifespan — startup logic (modern FastAPI pattern)
# # ─────────────────────────────────────────────
# # @asynccontextmanager turns this generator function into a context manager.
# # FastAPI runs everything BEFORE `yield` when the server starts,
# # and everything AFTER `yield` when the server shuts down.
# # This replaces the old deprecated @app.on_event("startup") decorator.
# @asynccontextmanager
# async def lifespan(app: FastAPI):

#     # Only try to load documents if DOCS_PATH is set in .env AND the folder exists
#     if DOCS_PATH and os.path.exists(DOCS_PATH):
#         print("Loading documents on startup...")
#         # KEY FIX: Use paragraph-based loader so build_index can apply
#         # section-aware chunking. Previously load_documents() returned a
#         # plain string, which caused word-based chunking to produce only
#         # 3 giant chunks from a 393-word document (each chunk = 5-6 sections).
#         # Now each policy section becomes its own focused chunk.
        
#         paragraphs = load_documents_as_paragraphs(DOCS_PATH)
#         build_index(paragraphs)
#         # # Step 1 : Read all .docx and .pdf files from the folder into one big string
#         # text = load_documents(DOCS_PATH)

#         # # Step 2 : Clean the text → chunk it → embed each chunk → store in FAISS index.
#         # # After this call, utils.index is populated and ready to answer queries.
#         # build_index(text)

#         print("Documents loaded successfully!")
#     else: 
#         print("Invalid missing the document path (DOCS_PATH) in .env")

#     # `yield` marks the boundary between startup and shutdown code.
#     # FastAPI keeps the server running until it receives a shutdown signal,
#     # then resumes here (nothing to clean up in our case).
#     yield

# # ─────────────────────────────────────────────
# # Create the FastAPI application
# # ─────────────────────────────────────────────
# # We pass `lifespan=lifespan` so FastAPI knows to run our startup code above.
# # IMPORTANT: this line must come AFTER the lifespan function is defined,
# # and AFTER load_dotenv() so that DOCS_PATH is already set when lifespan runs.
# app = FastAPI(lifespan=lifespan)

# # Attach CORS middleware so the browser doesn't block API calls from the frontend.
# # Defined in cors_config.py — currently allows all origins ("*") for local dev.
# add_cors_middleware(app)

# # ─────────────────────────────────────────────
# # Request body schemas (Pydantic models)
# # ─────────────────────────────────────────────

# # Pydantic automatically validates incoming JSON.
# # If a required field is missing or has the wrong type, FastAPI returns a 422 error.

# class LoadRequest(BaseModel):
#     folder_path: str   # Path to the folder containing HR policy documents

# class QueryRequest(BaseModel):
#     question: str      # The user's question text

# # ─────────────────────────────────────────────
# # Endpoint : POST /load-docs
# # ─────────────────────────────────────────────
# # Purpose  : Manually (re)load and re-index documents from a given folder.
# # Useful during development or if you want to swap in new documents at runtime
# # without restarting the server.
# @app.post("/load-docs")
# def load_docs(req: LoadRequest):

#     # # Read all supported documents from the provided folder path
#     # text = load_documents(req.folder_path)

#     # # Rebuild the FAISS vector index from the freshly loaded text
#     # build_index(text)
#     paragraphs = load_documents_as_paragraphs(req.folder_path)
#     build_index(paragraphs)
#     return {"message": "Documents processed and indexed successfully!!"}

# # ─────────────────────────────────────────────
# # Helper : build_prompt(context, query)
# # ─────────────────────────────────────────────
# # Constructs the final prompt string that gets sent to the LLM.
# # Prompt engineering is done here:
# #   - We tell the model its role ("strict assistant")
# #   - We give it strict rules so it doesn't hallucinate answers
# #   - We inject the retrieved document chunks as `context`
# #   - We append the user's actual `query`
# # The LLM should then answer ONLY from the provided context.

# def build_prompt(context, query):
#     return f"""You are a document reader. Your only job is to find and return the answer from the context below.

# STRICT RULES:
# 1. Read the context carefully.
# 2. Find the part that directly answers the question.
# 3. Return ONLY the relevant lines from the context that answer the question.
# 4. If the context does not contain a clear answer, respond with exactly:
#    "I don't have the answer for your query."
# 5. Never use your own knowledge. Never guess. Never explain.
# 6. Extract the relevant lines from the context
# 7. Combine them if needed
# 8. Keep the answer clear and direct
# 9. Do NOT say "I don't know" if answer exists
# FORMAT RULES:
# - If a policy name exists, include it as a heading
# - Then list related points under it
# - Use bullet points
# - Each point on new line
# - Keep it clean and readable
# - Do NOT write long paragraphs
# Context:
# {context}

# Question: {query}

# Answer (from context only):"""

# # ─────────────────────────────────────────────
# # Endpoint : POST /chatbot
# # ─────────────────────────────────────────────
# # Purpose  : Main chatbot endpoint. Receives the user's question,
# #            runs the full RAG pipeline, and returns the answer.
# # RAG pipeline = Retrieval-Augmented Generation:
# #   Retrieve relevant document chunks → Augment the prompt with them →
# #   Generate an answer using the LLM
# @app.post("/chatbot")
# def chatbot_query(req: QueryRequest):
#     """
#     Full RAG pipeline:
#     1. Greeting check → short-circuit if just a greeting
#     2. Semantic search → retrieve top matching document chunks
#     3. Relevance gate → fallback if score exceeds threshold
#     4. Build prompt → inject context + question
#     5. LLM call → generate grounded answer
#     6. Save to DB → persist interaction history
#     """
#     # Extract the question string from the validated request body
#     query = req.question

#     print("=" * 33)
#     print("User Query: ", query)

#     # ── Guard : index must be built before we can search ──
#     # utils.index is None until build_index() has been called at least once.
#     # This can happen if DOCS_PATH was missing/invalid at startup.
#     if utils.index is None:
#         print("Index not loaded")
#         return {"message": "Please load the documents."}

#     # ── Step 1 : Greeting check ──
#     # If the user just says "hi" / "hello" etc., skip the whole RAG pipeline
#     # and return a simple friendly response. No need to hit the LLM for this.
#     if is_greeting(query):
#         print("Detected: Greeting")
#         return {"answer": greeting_response()}

#     print("Detected: Normal User Greeting Query")

#     # ── Step 2 : Semantic search ──
#     # Converts the query into an embedding vector and searches the FAISS index.
#     # Returns:
#     #   results : list of the top-K most similar text chunks from the documents
#     #   score   : the L2 distance of the best match (lower = more similar)
#     results, score = search(query)
#     print(f"Top Score: {score}")

#     # ── Step 3 : Relevance gate ──
#     # If no results came back OR the best match is too far away (score is too high),
#     # the query is probably not covered by the HR documents → return fallback.
#     # SIMILARITY_THRESHOLD is tuned in .env — raise it to be more lenient,
#     # lower it to be stricter about what counts as "relevant".
#     if not results or score > SIMILARITY_THRESHOLD:
#         print("Result: Not relevant → Fallback")
#         return {"answer": fallback_response()}

#     print("Result: Relevant → Sending to LLM")

#     # ── Step 4 : Build context ──
#     # Join all retrieved chunks into one block of text.
#     # This becomes the "Context" section of the prompt.
#     context = "\n".join(results)

#     # ── Step 5 : Prompt Engineering ──
#     # Wrap the context and the user's question inside the structured prompt template.
#     # Good prompting here is what keeps the LLM grounded in the documents.
#     prompt = build_prompt(context, query)

#     # ── Step 6 : LLM call ──
#     # Send the full prompt to the local Ollama model (phi3 by default).
#     # generate_response() returns the model's plain-text reply string.
#     answer = generate_response(prompt)
#     # ✅ format output
#     answer = format_response(answer)

#     print("Final Answer: ", answer)
#     print("=" * 33)

#     save_chat(query, answer, "HR Policies")
#     # Return the answer as JSON — the frontend reads `data.answer`
#     return {"answer": answer}


# @app.get("/history")
# def get_history():
#     data = get_chat_history()
#     print("History fetched!")
#     return {"history": data}






# # from fastapi import FastAPI
# # import os
# # from pydantic import BaseModel
# # from dotenv import load_dotenv
# # from cors_config import add_cors_middleware

# # # Load environment variables
# # load_dotenv()

# # # Import utility functions
# # from utils import (load_documents, build_index, search, is_greeting, greeting_response, fallback_response)
# # from ollama_client import generate_response
# # # Import full module (IMPORTANT)
# # import utils

# # # Initialize FastAPI app
# # app = FastAPI()
# # add_cors_middleware(app)

# # # -----------------------------
# # # Config from .env
# # # -----------------------------
# # SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 1.5))
# # DOCS_PATH = os.getenv("DOCS_PATH")


# # # -----------------------------
# # # Request Models
# # # -----------------------------
# # class LoadRequest(BaseModel):
# #     folder_path : str # path to documents folder

# # class QueryRequest(BaseModel):
# #     question: str # user query

# # # -----------------------------
# # # Load Documents Endpoint
# # # -----------------------------
# # @app.post("/load-docs")
# # def load_docs(req: LoadRequest):
# #     # Step 1: Load all documents from folder
# #     text = load_documents(req.folder_path)
# #     # Step 2: Build FAISS index
# #     build_index(text)
# #     return {"message": "Documents processed and indexed successfully!!"}

# # # -----------------------------
# # # Application startup
# # # -----------------------------
# # # @app.on_event("startup")
# # # def startup_event():
# # #     if DOCS_PATH and os.path.exists(DOCS_PATH):
# # #         print("Loading documents on startup...")
# # #         text = load_documents(DOCS_PATH)
# # #         build_index(text)
# # #         print("Documents loaded successfully!")
# # #     else:
# # #         print("Invalid or missing DOCS_PATH in .env")


# # from contextlib import asynccontextmanager

# # @asynccontextmanager
# # async def lifespan(app: FastAPI):
# #     if DOCS_PATH and os.path.exists(DOCS_PATH):
# #         print("Loading documents on startup...")
# #         text = load_documents(DOCS_PATH)
# #         build_index(text)
# #         print("Documents loaded!")
# #     yield

# # app = FastAPI(lifespan=lifespan)

# # # -----------------------------
# # # Prompt Handling
# # # -----------------------------
# # def build_prompt(context, query):
# #     return f"""You are my personal strict assistant.
# # Rules:
# # 1. Answer from the document.
# # 2. Do not guess your own answers.
# # 3. If answer not found in the document, respond: 
# #     "I don't have the answer for your query, Please contact abc@gmail.com"
    
# #     Context:
# #     {context}

# #     Question: 
# #     {query}

# #     Answer:"""

# # # -----------------------------
# # # chatbot Endpoint
# # # -----------------------------
# # @app.post("/chatbot")
# # def chatbot_query(req: QueryRequest):
# #     query = req.question

# #     print("="*33)
# #     print("User Query: ", query)
    
# #     # Check if index is built
# #     if utils.index is None:
# #         print("Index not loaded")   # Debug log
# #         return {"message": "Please load the documents."}

# #     # Step 1: Handle greetings separately    
# #     if is_greeting(query):
# #         print("Detected: Greeting")   # 👈 Important
# #         return {"answer": greeting_response()}
    
# #     print("Detected: Normal Query")   # 👈 Important

# #     # Step 2: Search relevant chunks
# #     results, score = search(query)
# #     print(f"Top Score: {score}")   # Debug similarity
    
# #     # Step 3: Check similarity threshold
# #     # If score is high → not relevant → fallback
# #     if results is None or score > SIMILARITY_THRESHOLD:
# #         print("Result: Not relevant → Fallback")
# #         return {"answer": fallback_response()}
    
# #     print("Result: Relevant → Sending to LLM")

# #     # Step 4: Combine retrieved chunks as context
# #     context = "\n".join(results)

# #     # Step 5: Prompt Engineering
# #     prompt = build_prompt(context, query)

# #     # Step 6: Get response from LLM
# #     answer = generate_response(prompt)
# #     print("Final Answer: ", answer)
# #     print("="*33)
# #     return {"answer": answer}
