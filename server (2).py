"""
EduAI Pro — Flask Backend
Powered by Gemini 1.5 Flash + EasyOCR
Author: Generated for EduAI Pro frontend

Requirements:
    pip install flask flask-cors google-generativeai PyMuPDF easyocr pillow numpy

Usage:
    python app.py
    → runs on http://127.0.0.1:5000
"""

import os, re, io, base64, json, time, logging
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# ── Google Gemini ──
from google import genai

# ── PDF parsing ──
import fitz  # PyMuPDF

# ── EasyOCR ──
import easyocr
import numpy as np
from PIL import Image

# ─────────────────────────────────────────────
#  CONFIG  ← SET YOUR GEMINI API KEY HERE
# ─────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("EduAIPro")

app = Flask(__name__)
CORS(app)  # Allow requests from the HTML frontend

# ─────────────────────────────────────────────
#  GLOBAL STATE
# ─────────────────────────────────────────────
class AppState:
    syllabus_chunks: list[str] = []
    syllabus_name: str = ""
    syllabus_pages: int = 0
    chat_history: list[dict] = []
    questions_asked: int = 0
    syllabus_hits: int = 0
    out_of_syllabus: int = 0
    gemini_ok: bool = False
    ocr_reader = None   # lazy-loaded EasyOCR reader

state = AppState()

# ─────────────────────────────────────────────
#  GEMINI INIT
# ─────────────────────────────────────────────
def init_gemini():
    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        log.warning("⚠️  No Gemini API key set. Running in demo mode.")
        state.gemini_ok = False
        return
    try:
        state.client = genai.Client(api_key=GEMINI_API_KEY)
        # Quick test
        state.client.models.generate_content(model="gemini-1.5-flash", contents="hi")
        state.gemini_ok = True
        log.info("✅ Gemini 2.0 Flash connected.")
    except Exception as e:
        log.error(f"❌ Gemini init failed: {e}")
        state.gemini_ok = False

init_gemini()

# ─────────────────────────────────────────────
#  OCR READER (lazy init — first use)
# ─────────────────────────────────────────────
def get_ocr():
    if state.ocr_reader is None:
        log.info("Loading EasyOCR (first time, may take ~30 s)…")
        state.ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        log.info("EasyOCR ready.")
    return state.ocr_reader

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
CHUNK_SIZE = 500  # words per chunk

def chunk_text(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i+CHUNK_SIZE]) for i in range(0, len(words), CHUNK_SIZE)]

def find_relevant_chunks(question: str, chunks: list[str], top_k: int = 4) -> tuple[list[str], bool]:
    """Simple keyword-based retrieval (works offline, no embeddings needed)."""
    if not chunks:
        return [], False
    q_words = set(re.sub(r"[^a-z0-9 ]", "", question.lower()).split())
    scored = []
    for i, chunk in enumerate(chunks):
        c_words = set(re.sub(r"[^a-z0-9 ]", "", chunk.lower()).split())
        overlap = len(q_words & c_words)
        scored.append((overlap, i, chunk))
    scored.sort(reverse=True)
    best = scored[:top_k]
    in_syllabus = best[0][0] > 0 if best else False
    return [c for _, _, c in best if _ > 0], in_syllabus

def level_instruction(level: str) -> str:
    mapping = {
        "beginner":     "Explain like I'm 12 years old — use very simple language, fun analogies, and no jargon.",
        "intermediate": "Give a clear explanation using proper academic terms, examples, and step-by-step reasoning.",
        "expert":       "Provide an expert-level explanation with full derivations, academic depth, and technical precision.",
    }
    return mapping.get(level, mapping["intermediate"])

def demo_answer(question: str, level: str) -> str:
    return (
        f"**Demo Mode** — Gemini API key not configured.\n\n"
        f"You asked: *{question}*\n\n"
        f"Set `GEMINI_API_KEY` in `app.py` or as an environment variable to enable real AI answers.\n\n"
        f"💡 This is what EduAI Pro would say at *{level}* level once connected!"
    )

# ─────────────────────────────────────────────
#  ROUTES
# ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":    "ok",
        "gemini":    "connected" if state.gemini_ok else "demo",
        "chunks":    len(state.syllabus_chunks),
        "questions": state.questions_asked,
        "syllabus":  state.syllabus_name or None,
    })


@app.route("/stats", methods=["GET"])
def stats():
    return jsonify({
        "questions_asked": state.questions_asked,
        "syllabus_hits":   state.syllabus_hits,
        "out_of_syllabus": state.out_of_syllabus,
        "chunks":          len(state.syllabus_chunks),
    })


# ── UPLOAD SYLLABUS PDF ──────────────────────
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    if not file.filename.endswith(".pdf"):
        return jsonify({"error": "Only PDF files are accepted"}), 400

    try:
        pdf_bytes = file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = doc.page_count
        full_text = "\n\n".join(page.get_text() for page in doc)
        doc.close()

        if len(full_text.strip()) < 50:
            return jsonify({"error": "PDF appears to be empty or image-only. Try a text-based PDF."}), 400

        state.syllabus_chunks = chunk_text(full_text)
        state.syllabus_name   = file.filename
        state.syllabus_pages  = pages
        log.info(f"Syllabus loaded: {file.filename} | {pages} pages | {len(state.syllabus_chunks)} chunks")

        # Auto-generate a brief summary
        summary = _generate_summary()

        return jsonify({
            "message": "Syllabus uploaded successfully",
            "chunks":  len(state.syllabus_chunks),
            "pages":   pages,
            "summary": summary,
        })
    except Exception as e:
        log.error(f"Upload error: {e}")
        return jsonify({"error": str(e)}), 500


def _generate_summary() -> str:
    if not state.syllabus_chunks:
        return "No syllabus loaded."
    sample = "\n\n".join(state.syllabus_chunks[:6])  # first ~3000 words
    if not state.gemini_ok:
        return "📄 **Syllabus Loaded** (Demo Mode)\n\nGemini not connected — summary unavailable.\nUpload complete with " + str(len(state.syllabus_chunks)) + " chunks ready for search."
    prompt = (
        "You are an expert academic tutor. Below is an extract from a student's syllabus/textbook.\n"
        "Write a concise, well-structured summary covering:\n"
        "1. The main subject/course\n"
        "2. Key topics and chapters listed\n"
        "3. Important concepts and themes\n"
        "4. Study tips for this syllabus\n\n"
        "Format nicely using markdown. Be helpful and encouraging.\n\n"
        f"SYLLABUS EXTRACT:\n{sample}"
    )
    try:
        resp = state.client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
        return resp.text
    except Exception as e:
        return f"Summary generation failed: {e}"


# ── ASK QUESTION (text) ──────────────────────
@app.route("/ask", methods=["POST"])
def ask():
    data     = request.json or {}
    question = (data.get("question") or "").strip()
    level    = data.get("level", "intermediate")

    if not question:
        return jsonify({"error": "No question provided"}), 400

    state.questions_asked += 1

    # Retrieve relevant chunks
    relevant, in_syllabus = find_relevant_chunks(question, state.syllabus_chunks)

    if not state.gemini_ok:
        answer = demo_answer(question, level)
        source = "Demo Mode"
    else:
        context_block = ""
        if relevant:
            context_block = "\n\n---SYLLABUS CONTEXT---\n" + "\n\n".join(relevant[:3]) + "\n---END CONTEXT---\n"
            state.syllabus_hits += 1
            source = "Syllabus"
        else:
            state.out_of_syllabus += 1
            source = "General Knowledge"

        history_text = ""
        if state.chat_history:
            history_text = "\n".join(
                f"{'Student' if h['role']=='user' else 'Tutor'}: {h['content']}"
                for h in state.chat_history[-6:]
            )
            history_text = f"\n\nCONVERSATION HISTORY:\n{history_text}\n"

        prompt = (
            f"You are EduAI Pro, a brilliant and friendly Indian academic tutor. "
            f"{level_instruction(level)}\n"
            f"Use encouraging, personalized language. Mix English with Hindi phrases naturally when appropriate.\n"
            f"After explaining, add:\n"
            f"💡 KEY TAKEAWAY: [one-line summary]\n"
            f"🎯 PRACTICE: [one practice question]\n"
            f"📖 SYLLABUS REF: [chapter/topic if from syllabus]\n"
            f"{context_block}"
            f"{history_text}"
            f"\nSTUDENT QUESTION: {question}"
        )

        try:
            resp = state.client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
            answer = resp.text
        except Exception as e:
            log.error(f"Gemini error: {e}")
            return jsonify({"error": f"Gemini error: {e}"}), 500

    # Store in history
    state.chat_history.append({"role": "user",      "content": question})
    state.chat_history.append({"role": "assistant",  "content": answer})
    if len(state.chat_history) > 40:
        state.chat_history = state.chat_history[-40:]

    return jsonify({
        "answer":      answer,
        "source":      source,
        "in_syllabus": in_syllabus,
    })


# ── ASK WITH IMAGE (EasyOCR) ─────────────────
@app.route("/ask_image", methods=["POST"])
def ask_image():
    data     = request.json or {}
    image_b64 = data.get("image", "")
    level    = data.get("level", "intermediate")

    if not image_b64:
        return jsonify({"error": "No image provided"}), 400

    # Decode base64 image
    try:
        header, encoded = image_b64.split(",", 1) if "," in image_b64 else ("", image_b64)
        img_bytes = base64.b64decode(encoded)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = np.array(img)
    except Exception as e:
        return jsonify({"error": f"Image decode error: {e}"}), 400

    # OCR
    try:
        reader = get_ocr()
        results = reader.readtext(img_np)
        extracted_text = " ".join([r[1] for r in results]).strip()
        log.info(f"OCR extracted: {extracted_text[:100]}")
    except Exception as e:
        log.error(f"OCR error: {e}")
        return jsonify({"error": f"OCR failed: {e}"}), 500

    if not extracted_text:
        return jsonify({
            "answer": "⚠️ No text could be extracted from the image. Please make sure the image is clear and well-lit, and the text is readable.",
            "source": "Camera OCR",
            "in_syllabus": False,
        })

    # Now treat extracted text as a question
    state.questions_asked += 1
    relevant, in_syllabus = find_relevant_chunks(extracted_text, state.syllabus_chunks)

    if not state.gemini_ok:
        answer = f"**OCR Extracted:** *{extracted_text}*\n\n" + demo_answer(extracted_text, level)
        source = "Camera + Demo"
    else:
        context_block = ""
        if relevant:
            context_block = "\n\n---SYLLABUS CONTEXT---\n" + "\n\n".join(relevant[:3]) + "\n---END CONTEXT---\n"
            state.syllabus_hits += 1
            source = "Camera + Syllabus"
        else:
            state.out_of_syllabus += 1
            source = "Camera + General Knowledge"

        prompt = (
            f"You are EduAI Pro, a brilliant and friendly Indian academic tutor. "
            f"{level_instruction(level)}\n"
            f"A student captured this text from their textbook/notes using a camera:\n\n"
            f"OCR TEXT: {extracted_text}\n\n"
            f"Please explain this concept clearly. Add:\n"
            f"💡 KEY TAKEAWAY: [one-line summary]\n"
            f"🎯 PRACTICE: [one practice question]\n"
            f"📖 SYLLABUS REF: [chapter/topic if from syllabus]\n"
            f"{context_block}"
        )

        try:
            resp = state.client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
            answer = f"**📷 OCR Read:** *\"{extracted_text[:120]}{'…' if len(extracted_text)>120 else ''}\"*\n\n---\n\n{resp.text}"
        except Exception as e:
            return jsonify({"error": f"Gemini error: {e}"}), 500

    state.chat_history.append({"role": "user",     "content": f"[Camera] {extracted_text}"})
    state.chat_history.append({"role": "assistant", "content": answer})

    return jsonify({
        "answer":      answer,
        "source":      source,
        "in_syllabus": in_syllabus,
        "ocr_text":    extracted_text,
    })


# ── QUIZ GENERATION ──────────────────────────
@app.route("/quiz", methods=["POST"])
def quiz():
    data  = request.json or {}
    topic = (data.get("topic") or "").strip()
    count = min(int(data.get("count", 5)), 10)
    level = data.get("level", "intermediate")

    if not state.syllabus_chunks and not topic:
        return jsonify({"error": "Upload a syllabus PDF first, or provide a topic."}), 400

    if not state.gemini_ok:
        return jsonify({"questions": _demo_quiz(topic or "General Science", count)})

    # Build context
    relevant_chunks = state.syllabus_chunks[:8] if not topic else []
    if topic:
        relevant_chunks, _ = find_relevant_chunks(topic, state.syllabus_chunks)
    context = "\n\n".join(relevant_chunks[:5]) if relevant_chunks else f"Topic: {topic}"

    prompt = (
        f"You are EduAI Pro generating a quiz. "
        f"Create exactly {count} multiple-choice questions for a student at {level} level.\n"
        f"Topic/Context:\n{context}\n\n"
        f"Return ONLY valid JSON in this exact format (no markdown, no extra text):\n"
        f'{{"questions": [{{"q": "Question text", "opts": ["Option A", "Option B", "Option C", "Option D"], "ans": 0, "exp": "Explanation why A is correct"}}]}}\n'
        f"Make sure `ans` is the 0-based index of the correct option. All 4 options must be plausible."
    )

    try:
        resp = state.client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
        raw  = resp.text.strip()
        # Strip markdown code fences if present
        raw  = re.sub(r"^```json\s*", "", raw)
        raw  = re.sub(r"^```\s*",     "", raw)
        raw  = re.sub(r"\s*```$",     "", raw)
        data_out = json.loads(raw)
        return jsonify(data_out)
    except json.JSONDecodeError:
        log.warning("Gemini returned non-JSON for quiz, using demo.")
        return jsonify({"questions": _demo_quiz(topic or "Syllabus", count)})
    except Exception as e:
        log.error(f"Quiz error: {e}")
        return jsonify({"error": str(e)}), 500


def _demo_quiz(topic: str, count: int) -> list[dict]:
    base = [
        {"q": f"What is the primary focus of {topic}?",           "opts": ["Theoretical foundations", "Practical applications", "Historical development", "Mathematical modeling"], "ans": 0, "exp": "The primary focus is always the theoretical foundations that underpin the subject."},
        {"q": f"Which concept is central to understanding {topic}?","opts": ["Core principle A", "Core principle B", "Core principle C", "Core principle D"],                       "ans": 1, "exp": "Core principle B is the foundational concept most widely referenced in literature."},
        {"q": f"How is {topic} applied in real-world scenarios?",   "opts": ["Engineering design", "Medical research", "Economic modeling", "All of the above"],                    "ans": 3, "exp": "All options are valid applications depending on the domain context."},
        {"q": f"What is a key limitation of {topic}?",             "opts": ["Scalability issues", "No limitations", "Only theoretical", "Outdated concept"],                        "ans": 0, "exp": "Scalability is a documented limitation in many implementations."},
        {"q": f"Who contributed most significantly to {topic}?",    "opts": ["Ancient scholars", "19th century scientists", "20th century researchers", "Contemporary AI"],         "ans": 2, "exp": "Modern formalization occurred primarily in the 20th century."},
    ]
    return (base * 3)[:count]


# ── FLASHCARD GENERATION ─────────────────────
@app.route("/flashcards", methods=["POST"])
def flashcards():
    data  = request.json or {}
    topic = (data.get("topic") or "").strip()
    count = min(int(data.get("count", 10)), 20)
    level = data.get("level", "intermediate")

    if not state.gemini_ok:
        return jsonify({"cards": _demo_flashcards(topic or "General", count)})

    relevant_chunks = []
    if topic:
        relevant_chunks, _ = find_relevant_chunks(topic, state.syllabus_chunks)
    if not relevant_chunks:
        relevant_chunks = state.syllabus_chunks[:6]
    context = "\n\n".join(relevant_chunks[:4]) if relevant_chunks else f"Topic: {topic or 'General Knowledge'}"

    prompt = (
        f"You are EduAI Pro generating study flashcards for a student at {level} level.\n"
        f"Create exactly {count} flashcards from:\n{context}\n\n"
        f"Return ONLY valid JSON — no markdown, no extra text:\n"
        f'{{"cards": [{{"q": "Question on front", "a": "Concise answer on back"}}]}}\n'
        f"Make questions specific, answers concise (1-3 sentences). Cover key facts, formulas, definitions."
    )

    try:
        resp = state.client.models.generate_content(model="gemini-1.5-flash", contents=prompt)
        raw  = resp.text.strip()
        raw  = re.sub(r"^```json\s*", "", raw)
        raw  = re.sub(r"^```\s*",     "", raw)
        raw  = re.sub(r"\s*```$",     "", raw)
        return jsonify(json.loads(raw))
    except json.JSONDecodeError:
        return jsonify({"cards": _demo_flashcards(topic or "Syllabus", count)})
    except Exception as e:
        log.error(f"Flashcard error: {e}")
        return jsonify({"error": str(e)}), 500


def _demo_flashcards(topic: str, count: int) -> list[dict]:
    base = [
        {"q": f"Define {topic}.",                          "a": f"{topic} encompasses a set of principles, theories, and applications that form a fundamental domain of study."},
        {"q": f"List three key properties of {topic}.",    "a": "1. Universality — applies across contexts. 2. Scalability — works at multiple levels. 3. Reproducibility — results are consistent."},
        {"q": f"What formula governs {topic}?",            "a": "The governing equation depends on boundary conditions. Always verify units and dimensional consistency before applying."},
        {"q": f"Give a real-world example of {topic}.",    "a": f"{topic} is applied in engineering, medicine, economics, and everyday technology for optimization and analysis."},
        {"q": f"What are the limitations of {topic}?",     "a": "Key limitations: idealized assumptions may not hold, sensitivity to initial conditions, and computational complexity."},
        {"q": f"How did {topic} evolve historically?",     "a": "Originated from classical observations, formalized in the 20th century, and extended by modern computational methods."},
        {"q": f"Compare {topic} with a related concept.",  "a": "The main difference lies in scope and applicability — one addresses macroscopic behavior, the other microscopic."},
        {"q": f"Why is {topic} important for students?",   "a": "It builds analytical thinking, problem-solving skills, and provides the foundation for advanced study in STEM fields."},
        {"q": f"What experiment demonstrates {topic}?",    "a": "Control variables, vary the independent variable, measure outcomes, perform statistical analysis, compare with theory."},
        {"q": f"What are SI units related to {topic}?",    "a": "SI units ensure dimensional consistency. Always perform dimensional analysis before finalizing any calculation."},
    ]
    return (base * 3)[:count]


# ── SUMMARY ──────────────────────────────────
@app.route("/summary", methods=["GET"])
def summary():
    if not state.syllabus_chunks:
        return jsonify({"error": "No syllabus uploaded yet."}), 404
    return jsonify({
        "syllabus_name": state.syllabus_name,
        "total_chunks":  len(state.syllabus_chunks),
        "summary":       _generate_summary(),
    })


# ── CLEAR HISTORY ─────────────────────────────
@app.route("/history", methods=["DELETE"])
def clear_history():
    state.chat_history    = []
    state.questions_asked = 0
    state.syllabus_hits   = 0
    state.out_of_syllabus = 0
    return jsonify({"message": "History cleared."})


# ─────────────────────────────────────────────
#  RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    log.info("🚀 EduAI Pro backend starting on http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)
