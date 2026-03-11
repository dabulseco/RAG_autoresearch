"""
build_benchmark.py  —  BENCHMARK BUILDER USING LOCAL OLLAMA LLM
=================================================================
This script ingests your real STEM source documents (PDF, DOCX, TXT,
or plain text) and uses a locally running Ollama LLM to automatically
generate the corpus.json and questions.json benchmark files required
by the RAG AutoResearch system.

HOW IT WORKS (3 stages):
  Stage 1 — INGEST:   Extract raw text from your source files
  Stage 2 — CHUNK:    Split text into benchmark-sized passages
  Stage 3 — GENERATE: Ask Ollama to write student-style questions
                       for each passage (with known correct source)

OUTPUT:
  benchmark_data/
      biology/corpus.json + questions.json
      chemistry/corpus.json + questions.json
      ... (one folder per discipline you provide)

REQUIREMENTS:
  pip install pymupdf python-docx ollama requests

  Ollama must be running locally:
      ollama serve                     (starts the server)
      ollama pull llama3.2             (or whichever model you prefer)

USAGE:
  # Basic — point at a folder of documents, auto-detect discipline
  python build_benchmark.py --input_dir ./my_stem_docs

  # Specify discipline and model explicitly
  python build_benchmark.py \\
      --input_dir ./biology_notes \\
      --discipline biology \\
      --model llama3.2 \\
      --questions_per_chunk 3

  # Check which Ollama models you have installed
  python build_benchmark.py --list_models

  # Dry run — extract and chunk text only, no LLM calls
  python build_benchmark.py --input_dir ./docs --dry_run

Author: Dylan / KapCC AI Lab

# Install dependencies
pip install pymupdf python-docx ollama requests

# Check what models you have
python build_benchmark.py --list_models

# Test extraction only (no LLM calls yet)
python build_benchmark.py --input_dir ./my_bio_pdfs --dry_run

# Full run — biology folder, using llama3.2
python build_benchmark.py --input_dir ./my_bio_pdfs --discipline biology --model llama3.2

# For best JSON quality on larger models
python build_benchmark.py --input_dir ./chem_notes --discipline chemistry --model qwen2.5:7b --questions_per_chunk 3

"""

# ─────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────
import os
import re
import sys
import json
import time
import argparse
import requests
from pathlib import Path
from typing import List, Dict, Optional, Tuple


# ─────────────────────────────────────────────
# CONFIGURATION — Edit these defaults if needed
# ─────────────────────────────────────────────

# Ollama server address (change if running on a different host/port)
OLLAMA_BASE_URL = "http://localhost:11434"

# Default model — override with --model flag
# Good choices for question generation:
#   llama3.2        — fast, good quality, 3B params
#   llama3.1:8b     — better quality, needs ~8GB VRAM
#   mistral         — good for technical/scientific text
#   gemma3          — strong on educational content
#   qwen2.5:7b      — excellent JSON compliance
DEFAULT_MODEL = "llama3.2"

# Passage size for benchmark chunks (characters)
# These are LARGER than rag_pipeline chunks — each passage
# should be a coherent concept that a question can be asked about
PASSAGE_MIN_CHARS = 400    # skip passages shorter than this
PASSAGE_TARGET_CHARS = 800  # aim for passages around this length
PASSAGE_MAX_CHARS = 1800   # split passages longer than this

# How many questions to generate per passage
DEFAULT_QUESTIONS_PER_CHUNK = 2

# Where benchmark data is saved
BENCHMARK_DIR = Path("./benchmark_data")

# Discipline keywords for auto-detection from filenames/folder names
DISCIPLINE_KEYWORDS = {
    "biology":              ["bio", "biology", "cell", "genetics", "ecology",
                             "anatomy", "physiology", "microbio", "immunol"],
    "chemistry":            ["chem", "chemistry", "organic", "biochem",
                             "stoichiometry", "periodic", "molecular"],
    "physics":              ["phys", "physics", "mechanics", "thermodynamics",
                             "electromagnetism", "quantum", "relativity"],
    "environmental_science":["env", "environment", "ecology", "climate",
                             "sustainability", "conservation", "ecosystem"],
    "computer_science":     ["cs", "compsci", "computer", "programming",
                             "algorithm", "data_structure", "machine_learning",
                             "software", "network"],
}


# ─────────────────────────────────────────────
# STAGE 0: OLLAMA UTILITIES
# ─────────────────────────────────────────────

def check_ollama_running() -> bool:
    """
    Check whether the Ollama server is reachable.
    Returns True if running, False otherwise.
    """
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.ConnectionError:
        return False


def list_ollama_models() -> List[str]:
    """
    Return a list of model names currently installed in Ollama.
    Calls GET /api/tags which returns all locally available models.
    """
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        models = r.json().get("models", [])
        return [m["name"] for m in models]
    except Exception as e:
        print(f"  [Ollama] Could not fetch model list: {e}")
        return []


def ollama_generate(prompt: str, model: str, temperature: float = 0.3) -> str:
    """
    Send a prompt to a local Ollama model and return the full response text.

    Uses the /api/generate endpoint with stream=False so we get a single
    JSON response rather than a stream of tokens.

    Args:
        prompt:      The text prompt to send
        model:       Model name (must be installed via: ollama pull <model>)
        temperature: 0.0 = deterministic, 1.0 = creative. Use 0.2–0.4 for
                     structured JSON generation to reduce randomness.

    Returns:
        The model's response as a plain string.
    """
    payload = {
        "model":  model,
        "prompt": prompt,
        "stream": False,               # get full response in one shot
        "options": {
            "temperature": temperature,
            "num_predict": 1024,       # max tokens in response
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=120,               # 2-minute timeout per request
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()

    except requests.Timeout:
        print(f"  [Ollama] Timeout — model '{model}' took too long. Try a smaller model.")
        return ""
    except requests.ConnectionError:
        print(f"  [Ollama] Connection refused. Is Ollama running? Try: ollama serve")
        return ""
    except Exception as e:
        print(f"  [Ollama] Request failed: {e}")
        return ""


def parse_json_from_response(text: str) -> Optional[List[Dict]]:
    """
    Extract a JSON array from a model response that may contain
    extra text, markdown code fences, or <think> tags.

    Ollama models sometimes wrap JSON in ```json ... ``` or add
    preamble text. This function handles all common cases.

    Returns parsed list of dicts, or None if parsing fails.
    """
    if not text:
        return None

    # Strip <think>...</think> blocks (reasoning models like qwen3, deepseek-r1)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Strip markdown code fences: ```json ... ``` or ``` ... ```
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    text = text.strip()

    # Try to find a JSON array anywhere in the text
    # Look for the outermost [ ... ] block
    start = text.find("[")
    end   = text.rfind("]")

    if start == -1 or end == -1 or end <= start:
        return None

    json_str = text[start:end+1]

    try:
        parsed = json.loads(json_str)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        # Try a more aggressive cleanup: remove trailing commas before ] or }
        json_str = re.sub(r",\s*([\]}])", r"\1", json_str)
        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


# ─────────────────────────────────────────────
# STAGE 1: TEXT EXTRACTION
# Supports PDF, DOCX, TXT, and Markdown files
# ─────────────────────────────────────────────

def extract_text_from_file(filepath: Path) -> str:
    """
    Extract raw text from a source file.
    Supports: .pdf, .docx, .txt, .md

    For PDFs, uses PyMuPDF (fitz) — handles text-based PDFs well.
    For DOCX, uses python-docx.
    For TXT/MD, reads directly.

    Args:
        filepath: Path to the source document

    Returns:
        Extracted text as a single string. Returns "" if extraction fails.
    """
    suffix = filepath.suffix.lower()

    # ── PDF ──────────────────────────────────
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(str(filepath))
            pages = []
            for page in doc:
                pages.append(page.get_text())
            doc.close()
            return "\n\n".join(pages)
        except ImportError:
            print("  [Extract] PyMuPDF not installed. Run: pip install pymupdf")
            return ""
        except Exception as e:
            print(f"  [Extract] PDF error ({filepath.name}): {e}")
            return ""

    # ── DOCX ─────────────────────────────────
    elif suffix == ".docx":
        try:
            from docx import Document
            doc = Document(str(filepath))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)
        except ImportError:
            print("  [Extract] python-docx not installed. Run: pip install python-docx")
            return ""
        except Exception as e:
            print(f"  [Extract] DOCX error ({filepath.name}): {e}")
            return ""

    # ── TXT / MD / other text ─────────────────
    elif suffix in (".txt", ".md", ".rst", ".tex"):
        try:
            return filepath.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"  [Extract] Text read error ({filepath.name}): {e}")
            return ""

    else:
        print(f"  [Extract] Unsupported file type: {suffix} — skipping {filepath.name}")
        return ""


def find_source_files(input_dir: Path) -> List[Path]:
    """
    Recursively find all supported document files in a directory.
    Supported extensions: .pdf, .docx, .txt, .md

    Returns sorted list of file paths.
    """
    supported = {".pdf", ".docx", ".txt", ".md", ".rst"}
    files = []
    for f in sorted(input_dir.rglob("*")):
        if f.is_file() and f.suffix.lower() in supported:
            files.append(f)
    return files


# ─────────────────────────────────────────────
# STAGE 2: TEXT CHUNKING INTO BENCHMARK PASSAGES
# These are larger than RAG chunks — each should be
# a coherent concept unit suitable for a question.
# ─────────────────────────────────────────────

def split_into_passages(
    text: str,
    source_id: str,
    discipline: str,
    min_chars: int = PASSAGE_MIN_CHARS,
    max_chars: int = PASSAGE_MAX_CHARS,
) -> List[Dict]:
    """
    Split a document's text into benchmark-sized passages.

    Strategy:
      1. Split on double newlines (paragraph boundaries)
      2. Merge short paragraphs with their neighbors
      3. Split overly long paragraphs at sentence boundaries
      4. Filter out passages that are too short

    Each passage becomes one entry in corpus.json.

    Args:
        text:       Full document text
        source_id:  Unique identifier for this document
        discipline: STEM discipline label
        min_chars:  Skip passages shorter than this
        max_chars:  Split passages longer than this

    Returns:
        List of corpus document dicts with text, source, discipline.
    """
    # Clean up the text
    text = re.sub(r"\n{3,}", "\n\n", text)          # collapse excessive blank lines
    text = re.sub(r"[ \t]+", " ", text)              # normalize spaces
    text = re.sub(r"\n +", "\n", text)               # remove indentation artifacts

    # Split into paragraphs
    raw_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    # Merge short paragraphs with next paragraph
    merged = []
    buffer = ""
    for para in raw_paragraphs:
        if len(buffer) + len(para) < PASSAGE_TARGET_CHARS:
            buffer = (buffer + " " + para).strip() if buffer else para
        else:
            if buffer:
                merged.append(buffer)
            buffer = para
    if buffer:
        merged.append(buffer)

    # Split oversized passages at sentence boundaries
    passages = []
    for block in merged:
        if len(block) <= max_chars:
            passages.append(block)
        else:
            # Split at sentence boundaries
            sentences = re.split(r'(?<=[.!?])\s+', block)
            current = ""
            for sent in sentences:
                if len(current) + len(sent) <= max_chars:
                    current = (current + " " + sent).strip() if current else sent
                else:
                    if current:
                        passages.append(current)
                    current = sent
            if current:
                passages.append(current)

    # Build corpus document dicts, filtering short passages
    docs = []
    for i, passage in enumerate(passages):
        if len(passage) < min_chars:
            continue
        # Create a unique source ID per passage within the document
        passage_source_id = f"{source_id}_p{i:03d}" if len(passages) > 1 else source_id
        docs.append({
            "text":       passage,
            "source":     passage_source_id,
            "discipline": discipline,
        })

    return docs


# ─────────────────────────────────────────────
# STAGE 3: QUESTION GENERATION WITH OLLAMA
# ─────────────────────────────────────────────

# The prompt template for question generation.
# Key design decisions:
#   - Asks for student-phrased questions (conversational, not keyword-stuffed)
#   - Requires questions to be answerable ONLY from the given passage
#   - Requests strict JSON output for reliable parsing
#   - Uses low temperature (0.3) for consistency

QUESTION_GENERATION_PROMPT = """You are an expert STEM educator creating retrieval benchmark questions.

Given the passage below, generate exactly {n} questions that:
1. Are phrased the way a real student would ask them (conversational, natural)
2. Can ONLY be answered using information in THIS specific passage
3. Cover different aspects of the passage (not all about the same sentence)
4. Are clear and unambiguous

Passage (source ID: {source_id}):
\"\"\"
{passage_text}
\"\"\"

Respond with ONLY a valid JSON array. No preamble, no explanation, no markdown.
Each object must have exactly two fields: "query" and "relevant_source".

Example format:
[
  {{"query": "How does X relate to Y in this process?", "relevant_source": "{source_id}"}},
  {{"query": "What happens when Z occurs?", "relevant_source": "{source_id}"}}
]

Your JSON response:"""


def generate_questions_for_passage(
    passage: Dict,
    model: str,
    n_questions: int,
    retries: int = 2,
) -> List[Dict]:
    """
    Use a local Ollama model to generate benchmark questions for one passage.

    Sends the passage text to the model with a structured prompt,
    then parses the JSON response into question dicts.

    Args:
        passage:    A corpus document dict {text, source, discipline}
        model:      Ollama model name to use
        n_questions: How many questions to generate
        retries:    Number of retry attempts if JSON parsing fails

    Returns:
        List of question dicts: [{query: str, relevant_source: str}, ...]
        Returns empty list if generation fails after all retries.
    """
    prompt = QUESTION_GENERATION_PROMPT.format(
        n=n_questions,
        source_id=passage["source"],
        passage_text=passage["text"][:1500],   # truncate very long passages
    )

    for attempt in range(retries + 1):
        if attempt > 0:
            print(f"      Retry {attempt}/{retries}...")
            time.sleep(1)

        raw_response = ollama_generate(prompt, model=model, temperature=0.3)

        if not raw_response:
            continue

        questions = parse_json_from_response(raw_response)

        if questions is None:
            print(f"      [Parse] Could not extract JSON from response. Raw: {raw_response[:200]}")
            continue

        # Validate and clean each question object
        valid_questions = []
        for q in questions:
            if not isinstance(q, dict):
                continue
            query = q.get("query", "").strip()
            source = q.get("relevant_source", passage["source"]).strip()
            if query and len(query) > 10:
                valid_questions.append({
                    "query":           query,
                    "relevant_source": passage["source"],  # always use our known source ID
                })

        if valid_questions:
            return valid_questions[:n_questions]   # cap at requested count

    print(f"      [Warning] Failed to generate questions for passage: {passage['source']}")
    return []


# ─────────────────────────────────────────────
# DISCIPLINE AUTO-DETECTION
# ─────────────────────────────────────────────

def detect_discipline(path: Path) -> Optional[str]:
    """
    Attempt to auto-detect the STEM discipline from a file or folder name.
    Checks the file name, parent folder name, and grandparent folder name
    against known discipline keyword lists.

    Returns the matched discipline string, or None if no match found.
    """
    # Check the file name and its parent directories
    parts_to_check = [
        path.name.lower(),
        path.parent.name.lower(),
        path.parent.parent.name.lower(),
    ]

    combined = " ".join(parts_to_check)

    for discipline, keywords in DISCIPLINE_KEYWORDS.items():
        if any(kw in combined for kw in keywords):
            return discipline

    return None


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def build_benchmark_for_directory(
    input_dir:          Path,
    discipline:         Optional[str],
    model:              str,
    questions_per_chunk: int,
    dry_run:            bool,
    output_dir:         Path,
) -> None:
    """
    Full pipeline for one directory of source documents:
      1. Find all supported files
      2. Extract text from each
      3. Split into benchmark passages
      4. Generate questions via Ollama
      5. Write corpus.json and questions.json

    Args:
        input_dir:           Directory containing source documents
        discipline:          STEM discipline label (or None to auto-detect)
        model:               Ollama model name
        questions_per_chunk: Questions to generate per passage
        dry_run:             If True, skip Ollama calls and just show passages
        output_dir:          Root output directory (benchmark_data/)
    """
    print(f"\n{'='*60}")
    print(f"  Processing directory: {input_dir}")
    print(f"{'='*60}")

    # ── Find source files ──────────────────────────────────────
    files = find_source_files(input_dir)
    if not files:
        print(f"  [Warning] No supported files found in {input_dir}")
        print(f"  Supported types: .pdf, .docx, .txt, .md")
        return

    print(f"  Found {len(files)} source file(s)")

    # ── Determine discipline ───────────────────────────────────
    if discipline is None:
        discipline = detect_discipline(input_dir)
        if discipline:
            print(f"  Auto-detected discipline: {discipline}")
        else:
            # Use folder name as discipline
            discipline = input_dir.name.lower().replace(" ", "_")
            print(f"  No discipline match — using folder name: '{discipline}'")
            print(f"  (Use --discipline to override)")

    # ── Process each file ──────────────────────────────────────
    all_passages = []

    for file_path in files:
        print(f"\n  File: {file_path.name}")

        # Extract text
        text = extract_text_from_file(file_path)
        if not text.strip():
            print(f"    [Skip] No text extracted.")
            continue
        print(f"    Extracted {len(text):,} characters")

        # Build a clean source ID from the filename (no spaces/special chars)
        source_id = re.sub(r"[^a-zA-Z0-9_]", "_", file_path.stem)[:40].lower()

        # Split into passages
        passages = split_into_passages(text, source_id, discipline)
        print(f"    Split into {len(passages)} benchmark passage(s)")
        all_passages.extend(passages)

    if not all_passages:
        print(f"\n  [Error] No passages could be extracted. Check your source files.")
        return

    print(f"\n  Total passages across all files: {len(all_passages)}")

    # ── Dry run — stop here ────────────────────────────────────
    if dry_run:
        print(f"\n  DRY RUN — showing first 3 passages (no LLM calls made):")
        for p in all_passages[:3]:
            print(f"\n  --- {p['source']} ---")
            print(f"  {p['text'][:300]}...")
        return

    # ── Generate questions with Ollama ─────────────────────────
    print(f"\n  Generating questions using model: {model}")
    print(f"  Questions per passage: {questions_per_chunk}")
    print(f"  Estimated time: ~{len(all_passages) * 10}–{len(all_passages) * 30} seconds")

    all_questions = []
    failed_passages = 0

    for i, passage in enumerate(all_passages, 1):
        print(f"\n  [{i:3d}/{len(all_passages)}] {passage['source'][:50]}")
        print(f"    Passage preview: {passage['text'][:100].strip()}...")

        questions = generate_questions_for_passage(
            passage=passage,
            model=model,
            n_questions=questions_per_chunk,
        )

        if questions:
            all_questions.extend(questions)
            for q in questions:
                print(f"    ✓ Q: {q['query'][:80]}")
        else:
            failed_passages += 1
            print(f"    ✗ No questions generated for this passage.")

    # ── Save output files ──────────────────────────────────────
    disc_output_dir = output_dir / discipline
    disc_output_dir.mkdir(parents=True, exist_ok=True)

    corpus_path    = disc_output_dir / "corpus.json"
    questions_path = disc_output_dir / "questions.json"

    with open(corpus_path, "w", encoding="utf-8") as f:
        json.dump(all_passages, f, indent=2, ensure_ascii=False)

    with open(questions_path, "w", encoding="utf-8") as f:
        json.dump(all_questions, f, indent=2, ensure_ascii=False)

    # ── Summary ────────────────────────────────────────────────
    print(f"\n  {'─'*50}")
    print(f"  COMPLETE: {discipline}")
    print(f"  {'─'*50}")
    print(f"  Passages (corpus):   {len(all_passages)}")
    print(f"  Questions generated: {len(all_questions)}")
    print(f"  Failed passages:     {failed_passages}")
    print(f"  Saved to:")
    print(f"    {corpus_path}")
    print(f"    {questions_path}")

    if failed_passages > 0:
        print(f"\n  TIP: {failed_passages} passages had no questions generated.")
        print(f"  This often means the passage was too short or the model timed out.")
        print(f"  You can manually add questions to {questions_path}")


# ─────────────────────────────────────────────
# COMMAND-LINE INTERFACE
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Build RAG benchmark data from STEM documents using local Ollama LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES:

  # Process a folder of biology PDFs, auto-detect discipline
  python build_benchmark.py --input_dir ./bio_textbook_chapters

  # Specify discipline and use mistral model
  python build_benchmark.py --input_dir ./chem_notes --discipline chemistry --model mistral

  # Generate 3 questions per passage using llama3.1:8b
  python build_benchmark.py --input_dir ./physics_docs --model llama3.1:8b --questions_per_chunk 3

  # See what models you have installed
  python build_benchmark.py --list_models

  # Test extraction without making any LLM calls
  python build_benchmark.py --input_dir ./docs --dry_run

  # Process multiple discipline folders at once
  python build_benchmark.py --input_dir ./stem_docs/biology --discipline biology
  python build_benchmark.py --input_dir ./stem_docs/chemistry --discipline chemistry

TIPS:
  - Use qwen2.5:7b or llama3.1:8b for best JSON compliance
  - Use llama3.2 (3B) for fastest generation during testing
  - Review questions.json after generation — edit any ambiguous questions
  - Aim for 20-50 questions per discipline for reliable RAS scores
        """
    )

    parser.add_argument("--input_dir",           type=str,  default=None,
                        help="Directory containing source documents (PDF, DOCX, TXT, MD)")
    parser.add_argument("--discipline",           type=str,  default=None,
                        choices=list(DISCIPLINE_KEYWORDS.keys()) + [None],
                        help="STEM discipline label (auto-detected if not specified)")
    parser.add_argument("--model",                type=str,  default=DEFAULT_MODEL,
                        help=f"Ollama model to use for question generation (default: {DEFAULT_MODEL})")
    parser.add_argument("--questions_per_chunk",  type=int,  default=DEFAULT_QUESTIONS_PER_CHUNK,
                        help=f"Questions to generate per passage (default: {DEFAULT_QUESTIONS_PER_CHUNK})")
    parser.add_argument("--output_dir",           type=str,  default=str(BENCHMARK_DIR),
                        help=f"Output directory for benchmark data (default: {BENCHMARK_DIR})")
    parser.add_argument("--list_models",          action="store_true",
                        help="List all Ollama models currently installed and exit")
    parser.add_argument("--dry_run",              action="store_true",
                        help="Extract and chunk text only — no LLM calls, no files written")

    args = parser.parse_args()

    # ── List models mode ───────────────────────────────────────
    if args.list_models:
        print("\nChecking Ollama server...")
        if not check_ollama_running():
            print("  ERROR: Ollama is not running.")
            print("  Start it with:  ollama serve")
            sys.exit(1)
        models = list_ollama_models()
        if models:
            print(f"\nInstalled Ollama models ({len(models)}):")
            for m in models:
                print(f"  {m}")
        else:
            print("  No models installed. Pull one with: ollama pull llama3.2")
        sys.exit(0)

    # ── Require input_dir for all other modes ──────────────────
    if not args.input_dir:
        parser.print_help()
        print("\nERROR: --input_dir is required.")
        sys.exit(1)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"\nERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    # ── Check Ollama unless dry run ────────────────────────────
    if not args.dry_run:
        print(f"\nChecking Ollama server at {OLLAMA_BASE_URL}...")
        if not check_ollama_running():
            print("  ERROR: Ollama is not running or not reachable.")
            print("  Start it with:  ollama serve")
            print("  Then pull a model:  ollama pull llama3.2")
            sys.exit(1)

        models = list_ollama_models()
        if args.model not in models:
            # Try prefix match (e.g. "llama3.2" matches "llama3.2:latest")
            prefix_match = [m for m in models if m.startswith(args.model)]
            if prefix_match:
                args.model = prefix_match[0]
                print(f"  Model matched: {args.model}")
            else:
                print(f"  ERROR: Model '{args.model}' is not installed.")
                print(f"  Installed models: {models}")
                print(f"  Pull it with:  ollama pull {args.model}")
                sys.exit(1)

        print(f"  Ollama running ✓  Model: {args.model}")

    # ── Run the benchmark builder ──────────────────────────────
    build_benchmark_for_directory(
        input_dir=input_dir,
        discipline=args.discipline,
        model=args.model,
        questions_per_chunk=args.questions_per_chunk,
        dry_run=args.dry_run,
        output_dir=Path(args.output_dir),
    )

    print(f"\nDone. Next step:")
    print(f"  python run_experiment.py --id baseline --notes 'first run with real data'")


if __name__ == "__main__":
    main()
