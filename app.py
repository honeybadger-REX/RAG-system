# =============================================================
# app.py — Hugging Face Space entry point
# Uses hosted Inference API for generation (no local model weights,
# no GPU needed — this runs fine on a free CPU Space)
# =============================================================

import os
import pickle
import faiss
import gradio as gr
from sentence_transformers import SentenceTransformer, CrossEncoder
from huggingface_hub import InferenceClient

# =============================================================
# CONFIG
# =============================================================
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATOR_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RETRIEVE_K = 50
FINAL_K = 5

# =============================================================
# LOAD PRE-BUILT INDEX + CHUNKS
# (built once in Colab, then uploaded as files into this Space —
#  see deployment steps. The Space never rebuilds these itself.)
# =============================================================
index = faiss.read_index("rag_index.faiss")
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

# =============================================================
# LOAD MODELS
# embedder + reranker are small enough to load directly even on free CPU
# generation goes through the hosted Inference API instead — no heavy load here
# =============================================================
embedder = SentenceTransformer(EMBEDDING_MODEL)
reranker = CrossEncoder(RERANKER_MODEL)
client = InferenceClient(token=os.environ["HF_TOKEN"])   # set as a Space Secret, not hardcoded


# =============================================================
# PIPELINE FUNCTIONS (same logic as your Colab notebook)
# =============================================================
def retrieve_and_rerank(query, retrieve_k=RETRIEVE_K, final_k=FINAL_K):
    q_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q_vec, retrieve_k)
    candidates = [chunks[i] for i in ids[0] if i != -1]

    pairs = [[query, c] for c in candidates]
    rerank_scores = reranker.predict(pairs)

    ranked = sorted(zip(rerank_scores, candidates), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:final_k]]


def build_prompt(query, top_chunks):
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(top_chunks))
    return f"""Answer the QUESTION using only the CONTEXT below.
If the context doesn't contain the answer, say "I don't have enough information to answer that."
Cite the source number (like [1]) for every claim you make.

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""


def generate_answer(query, top_chunks):
    prompt = build_prompt(query, top_chunks)
    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        model=GENERATOR_MODEL,
        max_tokens=500
    )
    return response.choices[0].message.content


# =============================================================
# GRADIO UI — the actual deployed interface
# =============================================================
def chat_fn(message, history):
    top_chunks = retrieve_and_rerank(message)
    answer = generate_answer(message, top_chunks)
    return answer


demo = gr.ChatInterface(
    fn=chat_fn,
    title="RAG Q&A System",
    description="Ask a question — answers are grounded in the indexed document(s)."
)

if __name__ == "__main__":
    demo.launch()