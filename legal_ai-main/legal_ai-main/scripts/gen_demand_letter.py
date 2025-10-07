# scripts/gen_demand_letter.py
"""
Script to generate a professional demand letter for a legal case.

This script performs the following steps:
1. Fetches case data from the MCP server.
2. Loads precomputed embeddings (vectorstore) for the case documents.
3. Performs semantic search to retrieve the most relevant evidence snippets.
4. Builds a detailed prompt summarizing the case and evidence.
5. Generates a demand letter using OpenAI API (or falls back to a local template if OpenAI is not available).
6. Saves the final demand letter as a PDF in the output directory.
"""

import os
import argparse
import json
import numpy as np
import requests
from dotenv import load_dotenv
from fpdf import FPDF  # New import for PDF generation

# Load environment variables from .env
load_dotenv()

from openai import OpenAI

# ----------------------------
# Configuration
# ----------------------------
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
USE_OPENAI = bool(OPENAI_KEY)
MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:8000")

# Initialize OpenAI client if API key is available
if USE_OPENAI:
    client = OpenAI(api_key=OPENAI_KEY)


# ----------------------------
# Helper Functions
# ----------------------------
def load_vectorstore(case_id: str, vs_dir: str = "vectorstore"):
    """
    Load precomputed embeddings, texts, and metadata for a given case.

    Args:
        case_id (str): Unique case identifier.
        vs_dir (str): Directory containing vectorstore files.

    Returns:
        tuple: embeddings (np.ndarray), texts (list of str), metas (list of dict)

    Raises:
        FileNotFoundError: If any of the required vectorstore files are missing.
    """
    prefix = os.path.join(vs_dir, case_id)
    emb_path = prefix + "_embeds.npy"
    txt_path = prefix + "_texts.json"
    meta_path = prefix + "_metas.json"

    if not (os.path.exists(emb_path) and os.path.exists(txt_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(f"Vectorstore files missing for case {case_id}")

    embeds = np.load(emb_path)

    with open(txt_path, "r", encoding="utf-8") as f:
        texts = json.load(f)

    with open(meta_path, "r", encoding="utf-8") as f:
        metas = json.load(f)

    return embeds, texts, metas


def embed_query(q: str) -> np.ndarray:
    """
    Convert a textual query into an embedding vector.

    Args:
        q (str): The query string.

    Returns:
        np.ndarray: Embedding vector for the query.
    """
    if USE_OPENAI:
        # Use OpenAI embedding API
        res = client.embeddings.create(
            model="text-embedding-3-small",
            input=[q]
        )
        return np.array(res.data[0].embedding, dtype=np.float32)
    else:
        # Use local SentenceTransformer model if OpenAI is unavailable
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode([q], convert_to_numpy=True)[0]


def semantic_search(embeds: np.ndarray, query_emb: np.ndarray, top_k: int = 5):
    """
    Perform a semantic search to find the most relevant document chunks.

    Args:
        embeds (np.ndarray): Embeddings of all document chunks.
        query_emb (np.ndarray): Embedding vector of the query.
        top_k (int): Number of top results to return.

    Returns:
        tuple: Indices of top matches and their cosine similarity scores.
    """
    emb_norm = embeds / np.linalg.norm(embeds, axis=1, keepdims=True)
    q_norm = query_emb / np.linalg.norm(query_emb)
    sims = emb_norm.dot(q_norm)
    idxs = np.argsort(-sims)[:top_k]
    return idxs, sims[idxs]


def build_prompt(case_data: dict, evidence_snippets: list) -> str:
    """
    Construct the prompt text to send to OpenAI or use for local letter generation.

    Args:
        case_data (dict): Full case data including case info, parties, and events.
        evidence_snippets (list): Selected evidence chunks from semantic search.

    Returns:
        str: The prompt text containing case summary, parties, and evidence.
    """
    case = case_data["case"]
    plaintiff = next((p for p in case_data["parties"] if p["party_type"] == "plaintiff"), None)
    defendant = next((p for p in case_data["parties"] if p["party_type"] == "defendant"), None)
    total = sum([float(e["amount"]) for e in case_data["events"] if e.get("amount")])

    header = (
        f"Case: {case['case_id']} — {case['case_type']}\n"
        f"Plaintiff: {plaintiff['name'] if plaintiff else 'N/A'}\n"
        f"Defendant: {defendant['name'] if defendant else 'N/A'}\n\n"
    )

    facts = f"Case summary: {case.get('case_summary', '')}\n\n"

    evidence_text = "Evidence (selected):\n"
    for i, ev in enumerate(evidence_snippets, 1):
        snippet = ev['text'][:300].replace("\n", " ")
        evidence_text += f"{i}. {snippet}... — source: {ev['meta'].get('doc_filename')} p.{ev['meta'].get('page_no')}\n"

    prompt = (
            header + facts + evidence_text +
            f"\nKnown total (sum of case_events amounts): ${total:.2f}\n\n"
            "Please draft a professional demand letter using the above facts and evidence. "
            "Include in-line citations to the sources above and an itemized list of medical expenses/lost wages where possible."
    )
    return prompt


def generate_with_openai(prompt: str) -> str:
    """
    Generate the demand letter using OpenAI's GPT API.

    Args:
        prompt (str): The prompt text summarizing case facts and evidence.

    Returns:
        str: The generated demand letter text.
    """
    resp = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system",
             "content": "You are a legal assistant drafting a demand letter. Be professional and precise."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=1500,
        temperature=0.0
    )
    return resp.choices[0].message.content


def fallback_local_letter(case_data: dict, evidence_snippets: list) -> str:
    """
    Generate a basic demand letter locally without using OpenAI.

    Args:
        case_data (dict): Full case data including case info, parties, and events.
        evidence_snippets (list): Selected evidence chunks.

    Returns:
        str: The locally generated demand letter.
    """
    case = case_data["case"]
    plaintiff = next((p for p in case_data["parties"] if p["party_type"] == "plaintiff"), {})
    defendant = next((p for p in case_data["parties"] if p["party_type"] == "defendant"), {})
    total = sum([float(e["amount"]) for e in case_data["events"] if e.get("amount")]) or 0.0

    lines = []
    lines.append(f"{plaintiff.get('name', 'Plaintiff')} v. {defendant.get('name', 'Defendant')}")
    lines.append(f"Case ID: {case['case_id']}\n")
    lines.append("Dear Claims Examiner,\n")
    lines.append(
        f"We represent {plaintiff.get('name', 'the plaintiff')} in the above matter. {case.get('case_summary', '')}\n")
    lines.append("Summary of evidence:\n")

    for ev in evidence_snippets:
        snippet = ev['text'][:300].replace("\n", " ")
        lines.append(f"- {ev['meta'].get('doc_filename')} p.{ev['meta'].get('page_no')}: {snippet}...")

    lines.append("\nItemized known amounts from case events:")
    for e in case_data["events"]:
        if e.get("amount"):
            lines.append(f"- {e['event_type']} ({e['event_date']}): ${float(e['amount']):.2f}")

    lines.append(f"\nDemand: ${total:.2f} (medical + lost wages + expenses)\n")
    lines.append("Please respond within 30 days to discuss settlement.")
    return "\n".join(lines)


# ----------------------------
# PDF Generation Function
# ----------------------------
def save_as_pdf(text: str, file_path: str):
    """
    Save the given text as a PDF safely, preventing FPDF horizontal space errors.
    """
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Title
    pdf.set_font("Helvetica", 'B', 16)
    pdf.multi_cell(0, 10, "Demand Letter", align="C")
    pdf.ln(5)

    # Main text
    pdf.set_font("Helvetica", '', 12)

    # Use a fixed width slightly less than page width (210mm - margins)
    line_width = 180
    line_height = 8

    for line in text.split("\n"):
        line = line.replace("\t", "    ").strip()
        if not line:
            pdf.ln(line_height / 2)
            continue

        # For headers, use bold font
        if line.startswith("Case:") or line.startswith("Plaintiff:") or line.startswith("Defendant:"):
            pdf.set_font("Helvetica", 'B', 12)
        else:
            pdf.set_font("Helvetica", '', 12)

        # Let multi_cell wrap the text safely
        pdf.multi_cell(line_width, line_height, line)
        pdf.ln(1)

    pdf.output(file_path)



# ----------------------------
# Main Execution
# ----------------------------
def main(case_id: str, query: str = "medical expenses and lost wages", top_k: int = 5, mcp_url: str = MCP_URL):
    """
    Main workflow to generate a demand letter for a case and save as PDF.

    Steps:
    1. Fetch case details from MCP server.
    2. Load vectorstore embeddings.
    3. Encode the query and perform semantic search.
    4. Build a prompt with selected evidence.
    5. Generate the demand letter using OpenAI or fallback method.
    6. Save the letter as a PDF.
    """
    # Fetch case details
    response = requests.get(f"{mcp_url}/mcp/get_case_details/{case_id}")
    response.raise_for_status()
    case_data = response.json()

    # Load vectorstore
    embeds, texts, metas = load_vectorstore(case_id)

    # Encode query and perform semantic search
    q_emb = embed_query(query)
    idxs, scores = semantic_search(embeds, q_emb, top_k=top_k)
    evidence = [
        {"text": texts[int(idx)], "meta": metas[int(idx)], "score": float(scores[list(idxs).index(idx)])}
        for idx in idxs
    ]

    # Build prompt for letter generation
    prompt = build_prompt(case_data, evidence)

    # Generate demand letter
    if USE_OPENAI:
        try:
            letter_text = generate_with_openai(prompt)
        except Exception as e:
            print("OpenAI call failed:", e)
            letter_text = fallback_local_letter(case_data, evidence)
    else:
        letter_text = fallback_local_letter(case_data, evidence)

    # Save the letter as PDF
    out_dir = "output"
    os.makedirs(out_dir, exist_ok=True)
    out_path_pdf = os.path.join(out_dir, f"demand_letter_{case_id}.pdf")
    save_as_pdf(letter_text, out_path_pdf)

    print("Saved demand letter as PDF to", out_path_pdf)


# ----------------------------
# CLI Entry Point
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a demand letter PDF for a legal case")
    parser.add_argument("--case_id", required=True, help="Unique identifier for the case")
    parser.add_argument("--query", default="medical expenses and lost wages", help="Search query for evidence")
    parser.add_argument("--top_k", default=5, type=int, help="Number of top evidence snippets to retrieve")
    parser.add_argument("--mcp_url", default=MCP_URL, help="URL of the MCP API server")
    args = parser.parse_args()
    main(args.case_id, args.query, args.top_k, args.mcp_url)
