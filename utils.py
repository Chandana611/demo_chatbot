import os
import re
import numpy as np
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv

load_dotenv()

# -----------------------------
# Configurations from .env
# -----------------------------
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    150))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP",  40))
TOP_K         = int(os.getenv("TOP_K",           5))   # ← raised default to 5

# -----------------------------
# Load embedding model
# -----------------------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# Global variables
# -----------------------------
index  = None
chunks = []

# -----------------------------
# File Loaders
# -----------------------------
def load_docx(path):
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted.strip() + "\n"
    return text

def load_documents_as_paragraphs(folder):
    paragraphs = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        if file.startswith("~$"):
            continue
        if file.endswith(".docx"):
            text = load_docx(path)
        elif file.endswith(".pdf"):
            text = load_pdf(path)
        else:
            continue
        for p in text.split("\n"):
            p = p.strip()
            if p:
                paragraphs.append(p)
    return paragraphs

def load_documents(folder):
    """Legacy plain-text loader — kept for /load-docs endpoint compatibility."""
    return "\n".join(load_documents_as_paragraphs(folder))

# -----------------------------
# Format Response
# -----------------------------
def format_response(text: str) -> str:
    """
    Cleans LLM output:
    - Removes trailing fallback lines appended after a real answer.
    - Ensures bullet points on content lines.
    - Deduplicates lines.
    - Preserves a policy heading if the LLM included one.
    FIX: old version silently DROPPED any line containing "policy", which
    caused content like "Work From Home Policy: Allowed based on manager
    approval" to vanish. Now we only use the first such line as a heading
    and keep all remaining lines as bullets.
    """
    lines  = text.split("\n")
    title  = None
    body   = []
    seen   = set()

    # Phrases that indicate the LLM gave up AFTER producing a real answer.
    # We strip these only when there are already real bullet points.
    noise_phrases = [
        "i don't have the answer",
        "please contact",
        "not explicitly mentioned",
        "no specific details provided",
        "details not provided",
    ]

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        lower = line.lower()

        # Deduplicate
        key = lower.lstrip("-• ").strip()
        if key in seen:
            continue
        seen.add(key)

        # First line that looks like a policy heading → use as title
        if title is None and re.search(r"policy", lower):
            # Only treat it as a PURE heading if it has no detail content after the word
            # e.g. "Dress Code Policy" → heading  |  "Policy: do X" → keep as bullet
            heading_only = re.match(r"^[\d\.\s]*[\w\s]*(policy[\w\s]*)$", line, re.I)
            if heading_only and len(line.split()) <= 6:
                title = line
                continue

        body.append(line)

    # Remove noise lines only if we already have real content
    real_body = [l for l in body if not any(n in l.lower() for n in noise_phrases)]
    if real_body:
        body = real_body

    # Ensure every body line starts with "- "
    bulleted = []
    for line in body:
        if not line.startswith("-"):
            line = f"- {line}"
        bulleted.append(line)

    result = "\n".join(bulleted)
    if title:
        result = f"{title}\n{result}"
    return result

# -----------------------------
# Cleaning
# -----------------------------
def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# -----------------------------
# Section-Aware Chunking  (FIX: merge orphan detail-only chunks)
# -----------------------------
def chunk_by_sections(paragraphs):
    """
    Groups paragraphs into per-policy-section chunks.

    BUG FIXED: Previously, a section like "3. Work From Home Policy" was saved
    as its OWN chunk (heading only, no content) because the very next paragraph
    "Allowed based on manager approval…" was treated as a new heading (short,
    capital letter). The LLM then received only the heading chunk and said
    "no details provided."

    FIX: After building all section chunks, merge any chunk that is ONLY a
    heading (≤ 6 words, no period-separated detail) with the NEXT chunk that
    starts with the same heading text or is a detail-only chunk.

    Additionally: a "detail chunk" that has NO heading of its own is merged
    into the preceding section so context is never split across two retrievals.
    """
    section_chunks = []
    current_section = []

    def is_heading(text):
        if re.match(r"^\d+[\.\s]", text):        # "13.  Exit Policy"
            return True
        words = text.split()
        if len(words) <= 5 and text[0].isupper(): # "Casual Leave", "Sick Leave"
            return True
        return False

    for para in paragraphs:
        if is_heading(para) and current_section:
            section_chunks.append(" ".join(current_section).strip())
            current_section = [para]
        else:
            current_section.append(para)

    if current_section:
        section_chunks.append(" ".join(current_section).strip())

    # ── Post-process: merge heading-only orphans with the next chunk ──
    merged = []
    i = 0
    while i < len(section_chunks):
        chunk = section_chunks[i]
        words = chunk.split()
        # A chunk is "heading only" if it is very short AND has no sentence-ending punctuation
        is_orphan_heading = (
            len(words) <= 6
            and not re.search(r"[.!?]", chunk)
            and i + 1 < len(section_chunks)
        )
        if is_orphan_heading:
            # Merge with the following chunk
            merged.append(chunk + " " + section_chunks[i + 1])
            i += 2
        else:
            merged.append(chunk)
            i += 1

    return [c for c in merged if c.strip()]

# -----------------------------
# Word-based Chunking (fallback for plain strings)
# -----------------------------
def chunk_text(text):
    words = text.split()
    result = []
    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        if chunk.strip():
            result.append(chunk)
    return result

# -----------------------------
# Build FAISS Index
# -----------------------------
def build_index(text_or_paragraphs):
    global index, chunks

    if isinstance(text_or_paragraphs, list):
        chunks = chunk_by_sections(text_or_paragraphs)
    else:
        cleaned = clean_text(text_or_paragraphs)
        chunks  = chunk_text(cleaned)

    if not chunks:
        print("Warning: No chunks created. Check document content.")
        return

    embeddings = embed_model.encode(chunks, show_progress_bar=False)
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))

    print(f"Index built: {len(chunks)} chunks loaded.")
    for i, c in enumerate(chunks):
        print(f"  Chunk {i+1}: {c[:80]}...")

# -----------------------------
# Search
# -----------------------------
def search(query):
    query_vec = embed_model.encode([query])
    k = min(TOP_K, len(chunks))
    D, I = index.search(np.array(query_vec), k)
    results = [chunks[i] for i in I[0] if i < len(chunks)]
    score   = float(D[0][0])
    return results, score

# -----------------------------
# Greeting Detection
# -----------------------------
def is_greeting(text):
    greetings = [
        "hi", "hello", "good morning", "good afternoon", "good evening",
        "hey", "haiii", "hii", "hlo", "hai"
    ]
    cleaned = text.lower().strip()
    return any(cleaned.startswith(g) for g in greetings)

def greeting_response():
    return "Hello! How can I assist you with HR policies today?"

# -----------------------------
# Fallback
# -----------------------------
def fallback_response():
    return "I don't have an answer for your query. Please ask questions related to HR policies!"



# import os                      # For file and folder operations
# import re                      # For text cleaning using regex
# import numpy as np             # For numerical operations (arrays)
# from docx import Document      # To read .docx files
# from pypdf import PdfReader   # To read .pdf files
# from sentence_transformers import SentenceTransformer  # For embeddings
# import faiss                   # Vector database for similarity search
# from dotenv import load_dotenv

# # Load environment variables from .env file
# load_dotenv()

# # -----------------------------
# # Configurations from .env
# # -----------------------------
# CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 150))        # number of words per chunk
# CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 40))   # overlapping words between chunks
# TOP_K = int(os.getenv("TOP_K", 3))         # number of results to retrieve

# # -----------------------------
# # Load embedding model
# # -----------------------------
# # This model converts text into vector embeddings
# # Load embedding model (used to convert text → vectors)
# embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# # -----------------------------
# # Global variables (in-memory storage)
# # -----------------------------
# # Globals to store FAISS index and text chunks
# index = None   # FAISS index
# chunks = []      # stores chunked text

# # -----------------------------
# # File Loaders
# # -----------------------------
# def load_docx(path):
#     """
#     Reads a DOCX file and extracts all paragraph text.
#     Returns combined text as a single string.
#     """
#     # Reads DOCX file and extracts paragraph text
#     # Extract all paragraph text and join into one string
#     doc = Document(path)
#     return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

# def load_pdf(path):
#     """
#     Reads a PDF file and extracts text page by page.
#     Returns combined text as a single string.
#     """
#     # Reads PDF file and extracts text page by page
#     reader = PdfReader(path)
#     text = ""
#     for page in reader.pages:
#         # text += (page.extract_text() or "") + "\n"
#         extracted = page.extract_text()
#         if extracted:
#             text += extracted.strip() + "\n"
#     return text



# def load_documents_as_paragraphs(folder):
#     paragraphs = []

#     for file in os.listdir(folder):
#         path = os.path.join(folder, file)

#         if file.startswith("~$"):
#             continue

#         if file.endswith(".docx"):
#             text = load_docx(path)

#             # ✅ SAFE SPLIT
#             for p in text.split("\n"):
#                 p = p.strip()
#                 if p:
#                     paragraphs.append(p)

#         elif file.endswith(".pdf"):
#             text = load_pdf(path)

#             for p in text.split("\n"):
#                 p = p.strip()
#                 if p:
#                     paragraphs.append(p)

#     return paragraphs

# def load_documents(folder):
#     """
#     Legacy plain-text loader — kept for /load-docs endpoint compatibility.
#     """
#     return "\n".join(load_documents_as_paragraphs(folder))
 
# def format_response(text):
#     lines = text.split("\n")
#     cleaned = []
#     title = None

#     for line in lines:
#         line = line.strip()

#         if not line:
#             continue

#         # Detect heading (Policy names)
#         if "policy" in line.lower():
#             title = line
#             continue

#         # Add bullet points
#         if not line.startswith("-"):
#             line = f"- {line}"

#         cleaned.append(line)

#     # Remove duplicates
#     cleaned = list(dict.fromkeys(cleaned))

#     # Add title on top if found
#     if title:
#         return f"{title}\n" + "\n".join(cleaned)

#     return "\n".join(cleaned)


# # -----------------------------
# # Cleaning
# # -----------------------------
# def clean_text(text):
#     """
#     Cleans the text by:
#     - Removing extra spaces, tabs, and newlines
#     - Normalizing whitespace
#     """
 
#     # Replace multiple spaces/newlines with single space
#     # Remove extra spaces, newlines, tabs
#     text = re.sub(r"\s+", " ", text)
#     return text.strip()



# # -----------------------------
# # Section-Aware Chunking
# # -----------------------------
# def chunk_by_sections(paragraphs):
#     """
#     Groups document paragraphs into per-policy-section chunks.
 
#     WHY THIS EXISTS — the core problem:
#     -------------------------------------------------------
#     This document has ~393 words across 19 sections (~20 words/section).
#     With the default CHUNK_SIZE=150 words, only 3 chunks are created,
#     each containing 5-6 full policy sections mixed together.
 
#     When a user asks "what is the exit policy?", the retrieved chunk
#     contains Exit Policy + Communication Policy + IT Policy + more.
#     The LLM (especially a small 1B model) cannot reliably extract just
#     the exit policy lines from that noise — so it gives up and says
#     "I don't have the answer."
 
#     Section-aware chunking creates ~15-19 focused chunks (one per section),
#     so the retrieved context is tight and the LLM can answer precisely.
 
#     HOW IT WORKS:
#     -------------------------------------------------------
#     - A paragraph is treated as a section heading if it:
#         1. Starts with a number followed by a period (e.g. "13. Exit Policy")
#         2. Is short (<=5 words) and starts with a capital — sub-headings
#            like "Casual Leave", "Sick Leave", "Earned Leave"
#     - When a new heading is detected, everything accumulated so far
#       is saved as one chunk, and a new section begins.
#     """
#     section_chunks = []
#     current_section = []
 
#     def is_heading(text):
#         # Numbered top-level section: "13. Exit Policy"
#         if re.match(r"^\d+\.", text):
#             return True
#         # Short sub-heading: "Casual Leave", "Sick Leave"
#         words = text.split()
#         if len(words) <= 5 and text[0].isupper():
#             return True
#         return False
 
#     for para in paragraphs:
#         if is_heading(para) and current_section:
#             chunk = " ".join(current_section).strip()
#             if chunk:
#                 section_chunks.append(chunk)
#             current_section = [para]
#         else:
#             current_section.append(para)
 
#     # Save the final section
#     if current_section:
#         chunk = " ".join(current_section).strip()
#         if chunk:
#             section_chunks.append(chunk)
 
#     return section_chunks

# # -----------------------------
# # Chunking
# # -----------------------------
# def chunk_text(text):
#     """
#     Splits large text into smaller overlapping chunks.
    
#     Why:
#     - LLMs and embeddings work better with smaller pieces
#     - Overlap helps preserve context across chunks
#     """
#     # Split text into words
#     words = text.split()  # Convert text into word list
#     result = []
    
#     # Create chunks with overlap
#     for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
#         chunk = " ".join(words[i:i + CHUNK_SIZE])
#         if chunk.strip():
#             result.append(chunk)
#     return result

# # -----------------------------
# # Build FAISS Index
# # -----------------------------
# def build_index(text_or_paragraphs):
#     """
#     Creates a FAISS vector index from document content.
 
#     Accepts either:
#     - list of strings (paragraphs) → uses section-aware chunking (preferred for .docx)
#     - plain string → falls back to word-based chunking
 
#     Steps:
#     1. Chunk the content
#     2. Encode each chunk into an embedding vector
#     3. Store all vectors in a FAISS L2 index
#     """
#     global index, chunks
 
#     if isinstance(text_or_paragraphs, list):
#         chunks = chunk_by_sections(text_or_paragraphs)
#     else:
#         cleaned = clean_text(text_or_paragraphs)
#         chunks = chunk_text(cleaned)
 
#     if not chunks:
#         print("Warning: No chunks created. Check document content.")
#         return
 
#     embeddings = embed_model.encode(chunks, show_progress_bar=False)
 
#     dim = embeddings.shape[1]
#     index = faiss.IndexFlatL2(dim)
#     index.add(np.array(embeddings))
 
#     print(f"Index built: {len(chunks)} chunks loaded.")
#     for i, c in enumerate(chunks):
#         print(f"  Chunk {i+1}: {c[:80]}...")
 

# # def build_index(text):
# #     """
# #     Creates FAISS vector index from document text.
    
# #     Steps:
# #     1. Clean text
# #     2. Chunk text
# #     3. Convert chunks into embeddings
# #     4. Store embeddings in FAISS index
# #     """
# #     global index, chunks
# #     # Step 1: Clean text
# #     cleaned = clean_text(text)
# #     # Step 2: Split into chunks
# #     chunks = chunk_text(cleaned)

# #     if not chunks:
# #         print("Warning: No text chunks found. Check Document Content.")
# #         return

# #     # Step 3: Convert chunks to embeddings (vectors)
# #     # embeddings = embed_model.encode(chunks)
# #     embeddings = embed_model.encode(chunks, show_progress_bar=False)

# #     # Step 4: Create FAISS index
# #     dim = embeddings.shape[1]
# #     index = faiss.IndexFlatL2(dim)
# #     # Step 5: Add embeddings to index
# #     index.add(np.array(embeddings))
# #     print(f"Index built: {len(chunks)} chunks loaded.")



# # -----------------------------
# # Search
# # -----------------------------
# def search(query):
#     """
#     Performs semantic search:
    
#     Steps:
#     1. Convert user query into embedding
#     2. Search similar vectors in FAISS
#     3. Retrieve top matching chunks
#     4. Return results + similarity score
#     """    
#     # Convert query into embedding (must be 2D array)
#     # Convert user query into embedding
#     query_vec = embed_model.encode([query])
#     # FIX: cap TOP_K to available chunks to avoid FAISS returning -1 sentinel indices
#     k = min(TOP_K, len(chunks))
    
#     # Search similar chunks using FAISS 
#     # Perform similarity search
#     D, I = index.search(np.array(query_vec), k)
    
#     # Retrieve top matching chunks
#     # I[0] contains indices of the top-K matching chunks
#     # results = [chunks[i] for i in I[0]]
#     results = [chunks[i] for i in I[0] if i < len(chunks)]


#     # Distance score (lower = better match)
#     # score = D[0][0]
#     score = float(D[0][0])  # distance of the single best match

#     return results, score

# # -----------------------------
# # Greeting Detection
# # -----------------------------
# def is_greeting(text):
#     """
#     Checks if user input is a greeting.
#     Simple rule-based matching.
#     """
#     greetings = ["hi", "hello", "good morning", "hey", "haiii","hii", "hlo"]
#     # return any(g in text.lower() for g in greetings)
#     cleaned = text.lower().strip()
#     return any(cleaned.startswith(g) for g in greetings)

# def greeting_response():
#     """
#     Returns a predefined greeting response.
#     """
#     return "Hello! How can I assist you with HR policies today?"

# # -----------------------------
# # Fallback
# # -----------------------------
# def fallback_response():
#     """
#     Returns fallback message when no relevant answer is found.
#     """    
#     return "I don't have answer for your query. Please ask queries related to HR policies!"