import json
import os
import re
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pymupdf
from daytona import Daytona, DaytonaConfig
from dotenv import load_dotenv

load_dotenv()

DAYTONA_API_KEY = os.environ.get("DAYTONA_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
PDF_DIR = os.environ.get("PDF_DIR", "pdfs")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "2"))
PER_SANDBOX_TIMEOUT = int(os.environ.get("PER_SANDBOX_TIMEOUT", "600"))
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

if not DAYTONA_API_KEY:
    raise ValueError("Set DAYTONA_API_KEY in your environment or .env file.")
if not GROQ_API_KEY:
    raise ValueError("Set GROQ_API_KEY in your environment or .env file.")

config = DaytonaConfig(api_key=DAYTONA_API_KEY)
daytona = Daytona(config)


def list_pdfs(pdf_dir: str) -> List[Path]:
    folder = Path(pdf_dir)
    print("Resolved PDF folder:", folder.resolve())

    if not folder.exists():
        raise FileNotFoundError(f"PDF folder not found: {pdf_dir}")

    all_files = sorted(folder.iterdir())
    print("All files in folder:")
    for f in all_files:
        print(" -", f.name)

    pdfs = sorted([f for f in all_files if f.is_file() and f.suffix.lower() == ".pdf"])

    print("Matched PDF files:")
    for f in pdfs:
        print(" -", f.name)

    if not pdfs:
        raise ValueError(f"No PDF files found in {pdf_dir}")

    return pdfs


def extract_text_from_pdf_local(pdf_path: str) -> str:
    doc = pymupdf.open(pdf_path)
    try:
        pages = [page.get_text() for page in doc]
        text = "\n".join(pages).strip()
        return text[:80000]
    finally:
        doc.close()


def upload_file_to_sandbox(sandbox, local_path: str, remote_path: str) -> None:
    try:
        sandbox.fs.upload_file(local_path, remote_path)
    except TypeError:
        with open(local_path, "rb") as f:
            data = f.read()
        try:
            sandbox.fs.upload_file(data, remote_path)
        except TypeError:
            sandbox.fs.upload_file(data.decode("latin1"), remote_path)


import json

import json

def build_agent_code(article_text: str, original_filename: str) -> str:
    payload = {
        "source_file": original_filename,
        "article_text": article_text[:80000],
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    return f'''
import json
import os
import re
import time

from openai import OpenAI

payload = json.loads({payload_json!r})
SOURCE_FILE = payload["source_file"]
TEXT = payload["article_text"]

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

def chunk_text(text: str, max_chars: int = 4000, overlap: int = 300):
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

def clean_json_text(raw: str) -> str:
    raw = raw.strip()

    start = raw.find("{{")
    end = raw.rfind("}}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start:end+2]

    # remove trailing commas before }} or ]
    raw = re.sub(r",\\s*([}}\\]])", r"\\1", raw)
    return raw

def safe_json_loads(raw: str, fallback: dict):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            cleaned = clean_json_text(raw)
            return json.loads(cleaned)
        except Exception:
            return fallback

def call_groq(system_prompt: str, user_prompt: str, temperature: float = 0.2, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=temperature,
                messages=[
                    {{"role": "system", "content": system_prompt}},
                    {{"role": "user", "content": user_prompt}},
                ],
            )
            return response.choices[0].message.content.strip()

        except Exception as e:
            msg = str(e)

            # Retry on rate limit
            if "rate_limit_exceeded" in msg or "Rate limit reached" in msg:
                wait_time = 20 + attempt * 10
                time.sleep(wait_time)
                continue

            raise

    raise RuntimeError("Groq call failed after retries.")

chunks = chunk_text(TEXT, max_chars=4000, overlap=300)
intro_chunk = chunks[0] if chunks else TEXT[:4000]
analysis_chunks = chunks[:2]

meta_system = """
You analyze research papers and return JSON only.
Extract metadata from the excerpt.

Schema:
{{
  "title": "string",
  "methodology": "string",
  "keywords": ["string"],
  "summary": "string"
}}

Rules:
- Use only the text provided.
- Be concise.
- keywords: 3 to 8 items.
- Return valid JSON only.
""".strip()

meta_user = f"""
Source file:
{{SOURCE_FILE}}

Excerpt:
{{intro_chunk}}
""".strip()

meta_raw = call_groq(meta_system, meta_user)

meta = safe_json_loads(
    meta_raw,
    {{
        "title": SOURCE_FILE,
        "methodology": "Methodology unclear.",
        "keywords": [],
        "summary": ""
    }}
)

chunk_outputs = []

chunk_system = """
You analyze one chunk of a research paper and return JSON only.

Schema:
{{
  "findings": ["string"],
  "limitations": ["string"]
}}

Rules:
- Use only the text provided.
- Findings should be short and specific.
- Limitations should be explicit or strongly supported.
- Return valid JSON only.
""".strip()

for idx, chunk in enumerate(analysis_chunks, start=1):
    chunk_user = f"""
Chunk {{idx}} of {{len(analysis_chunks)}} from source file:
{{SOURCE_FILE}}

Text:
{{chunk}}
""".strip()

    raw = call_groq(chunk_system, chunk_user)

    obj = safe_json_loads(
        raw,
        {{
            "findings": [],
            "limitations": []
        }}
    )

    chunk_outputs.append(obj)

all_findings = []
all_limitations = []

for obj in chunk_outputs:
    for item in obj.get("findings", []):
        if item and item not in all_findings:
            all_findings.append(item)
    for item in obj.get("limitations", []):
        if item and item not in all_limitations:
            all_limitations.append(item)

merge_system = """
You merge partial research-paper analyses into one final result.
Return JSON only.

Schema:
{{
  "findings": ["string"],
  "limitations": ["string"]
}}

Rules:
- Deduplicate.
- Keep only the most important 3 to 5 findings.
- Keep only the most important 2 to 4 limitations.
- Return valid JSON only.
""".strip()

merge_user = json.dumps(
    {{
        "source_file": SOURCE_FILE,
        "partial_findings": all_findings,
        "partial_limitations": all_limitations
    }},
    ensure_ascii=False
)

merge_raw = call_groq(merge_system, merge_user)

merged = safe_json_loads(
    merge_raw,
    {{
        "findings": all_findings[:5],
        "limitations": all_limitations[:4]
    }}
)

result = {{
    "source_file": SOURCE_FILE,
    "title": meta.get("title", SOURCE_FILE),
    "methodology": meta.get("methodology", "Methodology unclear."),
    "findings": merged.get("findings", [])[:5],
    "limitations": merged.get("limitations", [])[:4],
    "keywords": meta.get("keywords", [])[:8],
    "summary": meta.get("summary", ""),
    "confidence": 0.8
}}

print(json.dumps(result, ensure_ascii=False))
'''.strip()


def run_agent_for_pdf(pdf_path: Path) -> Dict[str, Any]:
    sandbox = None
    try:
        article_text = extract_text_from_pdf_local(str(pdf_path))
        if not article_text.strip():
            raise RuntimeError(f"No text extracted from {pdf_path.name}")

        sandbox = daytona.create()

        install_resp = sandbox.process.exec(
            "python -m pip install --quiet openai",
            cwd="/home/daytona",
            timeout=300,
        )
        if install_resp.exit_code != 0:
            raise RuntimeError(
                f"Sandbox dependency install failed for {pdf_path.name}: {install_resp.result}"
            )

        remote_script_path = "/home/daytona/agent.py"

        code = build_agent_code(
            article_text=article_text,
            original_filename=pdf_path.name,
        )

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".py") as tmp:
            tmp.write(code)
            local_script_path = tmp.name

        try:
            upload_file_to_sandbox(sandbox, local_script_path, remote_script_path)
        finally:
            try:
                os.remove(local_script_path)
            except OSError:
                pass

        run_resp = sandbox.process.exec(
            f"python {remote_script_path}",
            cwd="/home/daytona",
            env={
                "GROQ_API_KEY": GROQ_API_KEY,
                "GROQ_MODEL": GROQ_MODEL,
            },
            timeout=PER_SANDBOX_TIMEOUT,
        )
        if run_resp.exit_code != 0:
            raise RuntimeError(
                f"Agent failed for {pdf_path.name}: exit_code={run_resp.exit_code}, result={run_resp.result}"
            )

        return json.loads(run_resp.result)

    finally:
        if sandbox is not None:
            try:
                sandbox.delete()
            except Exception:
                pass


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    keyword_counts: Counter = Counter()
    limitation_counts: Counter = Counter()
    model_counts: Counter = Counter()

    for r in results:
        keyword_counts.update(r.get("keywords", []))
        limitation_counts.update([x.strip() for x in r.get("limitations", []) if x.strip()])
        model_counts.update([GROQ_MODEL])

    top_keywords = [
        {"keyword": k, "count": v}
        for k, v in keyword_counts.most_common(12)
    ]

    common_limitations = [
        {"limitation": k, "count": v}
        for k, v in limitation_counts.most_common(10)
    ]

    research_gaps = []
    all_lim_text = " ".join(k.lower() for k in limitation_counts.keys())
    if "sample" in all_lim_text:
        research_gaps.append("Need larger-sample validation.")
    if "generalizability" in all_lim_text or "generalisability" in all_lim_text:
        research_gaps.append("Need broader external validation.")
    if "future work" in all_lim_text:
        research_gaps.append("Need follow-up studies on unanswered questions.")
    if not research_gaps:
        research_gaps.append("Need deeper cross-paper synthesis and validation.")

    return {
        "paper_count": len(results),
        "per_paper": results,
        "top_keywords": top_keywords,
        "common_limitations": common_limitations,
        "research_gaps": research_gaps,
        "models_used": dict(model_counts),
    }


def main() -> None:
    pdfs = list_pdfs(PDF_DIR)
    print(f"Loaded {len(pdfs)} PDFs from {PDF_DIR}")

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_pdf = {
            executor.submit(run_agent_for_pdf, pdf): pdf for pdf in pdfs
        }

        for future in as_completed(future_to_pdf):
            pdf = future_to_pdf[future]
            try:
                result = future.result()
                print(f"Finished: {pdf.name}")
                results.append(result)
            except Exception as e:
                print(f"Failed: {pdf.name} -> {e}")
                failures.append({"file": pdf.name, "error": str(e)})

    output = {
        "summary": aggregate_results(results) if results else {
            "paper_count": 0,
            "per_paper": [],
            "top_keywords": [],
            "common_limitations": [],
            "research_gaps": [],
            "models_used": {},
        },
        "failures": failures,
    }

    with open("research_synthesis_output.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\\nSaved final report to research_synthesis_output.json")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()