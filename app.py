import os
import re
import uuid
import shutil
import base64
import zipfile
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from PIL import Image
import edge_tts

try:
    from google import genai as google_genai
except ImportError:
    google_genai = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

app = FastAPI(title="AI Professor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


class TextToolRequest(BaseModel):
    text: str
    mode: str  # paraphrase | humanize | en_to_hi | hi_to_en
    tone: Optional[str] = "academic"


class ResearchConvertRequest(BaseModel):
    source_type: str  # "arxiv" | "text"
    arxiv_input: Optional[str] = ""
    raw_text: Optional[str] = ""
    title: Optional[str] = "Research Paper"
    language: str = "English"
    output_format: str = "reel_script"
    generate_audio: bool = True


def _gemini_client():
    if not GEMINI_API_KEY or google_genai is None:
        return None
    return google_genai.Client(api_key=GEMINI_API_KEY)


def _openai_client():
    if not OPENAI_API_KEY or OpenAI is None:
        return None
    return OpenAI(api_key=OPENAI_API_KEY)


async def generate_llm_text(
    prompt: str,
    system_instruction: str = "You are AI Professor, a clear, accurate academic and multimodal assistant.",
) -> str:
    g_client = _gemini_client()
    if g_client is not None:
        resp = g_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=f"{system_instruction}\n\n{prompt}",
        )
        if getattr(resp, "text", None):
            return resp.text.strip()

    o_client = _openai_client()
    if o_client is not None:
        resp = o_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
        )
        return (resp.choices[0].message.content or "").strip()

    cleaned = re.sub(r"\s+", " ", prompt.split("INPUT TEXT:")[-1] if "INPUT TEXT:" in prompt else prompt).strip()
    return f"[Demo Mode - Set GEMINI_API_KEY or OPENAI_API_KEY for full AI output]\n\nSummary:\n{cleaned[:1200]}"


async def analyze_image_with_llm(image_path: Path, custom_prompt: str) -> str:
    g_client = _gemini_client()
    if g_client is not None:
        img = Image.open(image_path)
        resp = g_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[custom_prompt, img],
        )
        if getattr(resp, "text", None):
            return resp.text.strip()

    o_client = _openai_client()
    if o_client is not None:
        b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        resp = o_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": custom_prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    with Image.open(image_path) as im:
        w, h = im.size
        fmt = im.format
    return f"[Demo Mode - Set GEMINI_API_KEY or OPENAI_API_KEY for full OCR and vision]\nImage: {fmt}, {w}x{h}px."


async def transcribe_audio_file(audio_path: Path, language_hint: str = "") -> str:
    o_client = _openai_client()
    if o_client is not None:
        with open(audio_path, "rb") as f:
            kwargs = {"model": "whisper-1", "file": f}
            if language_hint in ("en", "hi"):
                kwargs["language"] = language_hint
            tr = o_client.audio.transcriptions.create(**kwargs)
            return (tr.text or "").strip()

    g_client = _gemini_client()
    if g_client is not None:
        uploaded = g_client.files.upload(file=str(audio_path))
        resp = g_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                "Transcribe this audio accurately into text. Preserve Hindi (Devanagari) and English words as spoken. Return only the transcription.",
                uploaded,
            ],
        )
        if getattr(resp, "text", None):
            return resp.text.strip()

    return f"[Demo Mode - Set OPENAI_API_KEY or GEMINI_API_KEY for speech-to-text] Received audio file: {audio_path.name} ({audio_path.stat().st_size} bytes)."


def extract_arxiv_id(arxiv_input: str) -> str:
    text = (arxiv_input or "").strip()
    m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})", text)
    if not m:
        raise HTTPException(status_code=400, detail="Please enter a valid arXiv ID or URL (e.g., 2401.12345).")
    return m.group(1)


async def fetch_arxiv_abstract_and_text(arxiv_id: str) -> tuple[str, str]:
    api_url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.get(api_url)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail="Could not reach arXiv API.")

    xml = r.text
    entries = xml.split("<entry>")[1:]
    if not entries:
        raise HTTPException(status_code=404, detail=f"No arXiv record found for {arxiv_id}.")
    entry = entries[0]
    title_match = re.search(r"<title>(.*?)</title>", entry, re.S)
    summary_match = re.search(r"<summary>(.*?)</summary>", entry, re.S)
    title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else f"arXiv:{arxiv_id}"
    abstract = re.sub(r"\s+", " ", summary_match.group(1)).strip() if summary_match else ""
    return title, f"Title: {title}\narXiv ID: {arxiv_id}\n\nAbstract:\n{abstract}"


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    chunks = []
    for idx, page in enumerate(reader.pages[:30], start=1):
        txt = page.extract_text() or ""
        if txt.strip():
            chunks.append(f"--- Page {idx} ---\n{txt.strip()}")
    return "\n\n".join(chunks)


def extract_text_from_latex(tex_path: Path) -> str:
    if tex_path.suffix.lower() == ".zip":
        extract_dir = OUTPUT_DIR / f"tex_{uuid.uuid4().hex[:8]}"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tex_path, "r") as zf:
            zf.extractall(extract_dir)
        tex_files = list(extract_dir.rglob("*.tex"))
        combined = [tf.read_text(encoding="utf-8", errors="ignore") for tf in tex_files[:15]]
        raw = "\n\n".join(combined)
        shutil.rmtree(extract_dir, ignore_errors=True)
    else:
        raw = tex_path.read_text(encoding="utf-8", errors="ignore")

    no_comments = re.sub(r"(?<!\\)%.*", "", raw)
    no_math_env = re.sub(
        r"\\begin\{(equation|align|gather|multline)\*?\}.*?\\end\{\1\*?\}",
        " [Formula] ",
        no_comments,
        flags=re.S,
    )
    clean = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^}]*)\}", r"\1", no_math_env)
    clean = re.sub(r"\\[a-zA-Z]+\*?", " ", clean)
    clean = re.sub(r"[{}]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


async def synthesize_voice_mp3(script_text: str, language: str) -> Optional[str]:
    clean_speech = re.sub(r"[#*_`>\[\]]", " ", script_text)
    clean_speech = re.sub(r"\s+", " ", clean_speech).strip()[:3000]
    if not clean_speech:
        return None
    voice = "hi-IN-MadhurNeural" if language.lower() == "hindi" else "en-IN-NeerjaNeural"
    filename = f"narration_{uuid.uuid4().hex[:10]}.mp3"
    out_file = OUTPUT_DIR / filename
    try:
        communicate = edge_tts.Communicate(clean_speech, voice=voice)
        await communicate.save(str(out_file))
        return f"/outputs/{filename}"
    except Exception:
        return None


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_file = BASE_DIR / "ai_professor.html"
    if html_file.exists():
        return html_file.read_text(encoding="utf-8")
    return HTMLResponse("<h1>AI Professor</h1><p>Place ai_professor.html alongside app.py.</p>")


@app.post("/api/research/convert")
async def convert_research(req: ResearchConvertRequest):
    if req.source_type == "arxiv":
        arxiv_id = extract_arxiv_id(req.arxiv_input or "")
        fetched_title, content = await fetch_arxiv_abstract_and_text(arxiv_id)
        paper_title = req.title or fetched_title
    else:
        content = (req.raw_text or "").strip()
        if not content:
            raise HTTPException(status_code=400, detail="Please provide research paper text or upload a PDF/LaTeX file.")
        paper_title = req.title or "Uploaded Research Paper"

    format_prompts = {
        "reel_script": (
            f"Create a crisp 60-second educational video reel script in {req.language} based on this research paper. "
            "Include Hook, Core Problem, Key Method/Finding, and Real-World Impact with scene/visual cues."
        ),
        "podcast_script": (
            f"Write an engaging two-host academic podcast conversation (Host & Researcher) in {req.language} explaining this research clearly for students and educators."
        ),
        "slides": (
            f"Generate an 8-slide presentation outline in {req.language}. For each slide provide: Slide Title, 3 concise bullet points, and Speaker Notes."
        ),
        "poster": (
            f"Generate a structured academic conference poster layout in {req.language} with sections: Title, Background, Methodology, Key Results, Conclusion, and Takeaways."
        ),
        "social_thread": (
            f"Write a clear 6-part research summary thread in {req.language} for LinkedIn/X that makes complex findings easy to grasp."
        ),
        "summary": (
            f"Provide a clear, plain-language research brief in {req.language} covering Objective, Methodology, Findings, Limitations, and Practical Significance."
        ),
    }

    instruction = format_prompts.get(req.output_format, format_prompts["summary"])
    prompt = f"{instruction}\n\nPaper Title: {paper_title}\n\nINPUT TEXT:\n{content[:18000]}"
    output_text = await generate_llm_text(
        prompt,
        system_instruction="You are AI Professor, democratizing research into clear, accurate educational formats.",
    )

    audio_url = await synthesize_voice_mp3(output_text, req.language) if req.generate_audio else None
    return {
        "title": paper_title,
        "format": req.output_format,
        "language": req.language,
        "result": output_text,
        "audio_url": audio_url,
    }


@app.post("/api/research/upload-paper")
async def upload_paper(
    file: UploadFile = File(...),
    language: str = Form("English"),
    output_format: str = Form("summary"),
    generate_audio: bool = Form(True),
):
    suffix = Path(file.filename or "paper.pdf").suffix.lower()
    temp_path = OUTPUT_DIR / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        if suffix == ".pdf":
            extracted = extract_text_from_pdf(temp_path)
        elif suffix in (".tex", ".zip"):
            extracted = extract_text_from_latex(temp_path)
        else:
            extracted = temp_path.read_text(encoding="utf-8", errors="ignore")
    finally:
        temp_path.unlink(missing_ok=True)

    if not extracted.strip():
        raise HTTPException(status_code=400, detail="Could not extract readable text from the uploaded paper.")

    req = ResearchConvertRequest(
        source_type="text",
        raw_text=extracted,
        title=file.filename or "Uploaded Paper",
        language=language,
        output_format=output_format,
        generate_audio=generate_audio,
    )
    return await convert_research(req)


@app.post("/api/tools/text")
async def run_text_tool(req: TextToolRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    if req.mode == "paraphrase":
        prompt = (
            f"Paraphrase the following text in a '{req.tone or 'academic'}' tone. "
            "Preserve exact meaning and technical accuracy while improving clarity and sentence variety.\n\nINPUT TEXT:\n" + text
        )
    elif req.mode == "humanize":
        prompt = (
            "Rewrite the following text so it sounds natural, clear, idiomatic, and human-authored. "
            "Remove robotic AI clichés, stiff transitions, and repetitive phrasing while keeping factual accuracy.\n\nINPUT TEXT:\n" + text
        )
    elif req.mode == "en_to_hi":
        prompt = (
            "Translate the following English text into natural, clear, accurate Hindi (Devanagari script). "
            "Keep established technical terms clear and readable.\n\nINPUT TEXT:\n" + text
        )
    elif req.mode == "hi_to_en":
        prompt = (
            "Translate the following Hindi text into natural, clear, idiomatic English suitable for academic and general readers.\n\nINPUT TEXT:\n" + text
        )
    else:
        raise HTTPException(status_code=400, detail="Unsupported text tool mode.")

    result = await generate_llm_text(prompt)
    return {"mode": req.mode, "result": result}


@app.post("/api/tools/image-to-text")
async def image_to_text(
    image: UploadFile = File(...),
    instruction: str = Form("Extract all visible text accurately (OCR) and then provide a concise explanation of what the image shows."),
):
    suffix = Path(image.filename or "image.png").suffix.lower() or ".png"
    temp_img = OUTPUT_DIR / f"img_{uuid.uuid4().hex[:8]}{suffix}"
    with open(temp_img, "wb") as f:
        shutil.copyfileobj(image.file, f)

    try:
        result = await analyze_image_with_llm(temp_img, instruction)
    finally:
        temp_img.unlink(missing_ok=True)

    return {"result": result}


@app.post("/api/tools/voice-to-text")
async def voice_to_text(
    audio: UploadFile = File(...),
    language_hint: str = Form(""),
):
    suffix = Path(audio.filename or "recording.webm").suffix.lower() or ".webm"
    temp_audio = OUTPUT_DIR / f"voice_{uuid.uuid4().hex[:8]}{suffix}"
    with open(temp_audio, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    try:
        transcript = await transcribe_audio_file(temp_audio, language_hint=language_hint)
    finally:
        temp_audio.unlink(missing_ok=True)

    return {"transcript": transcript}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)