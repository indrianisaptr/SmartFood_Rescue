"""
Modul rekomendasi berbasis LLM vision (Groq).

Alur: gambar (dikecilkan) + hasil klasifikasi YOLO + confidence -> model vision
-> JSON {jenis, sesuai, saran}.

"""
from dotenv import load_dotenv
load_dotenv()

import base64
import io
import json
import os
import random

from groq import Groq
from PIL import Image

MODEL_DEFAULT = "qwen/qwen3.8-27b"  # VERIFIKASI nama ini
MODEL = os.environ.get("GROQ_MODEL", MODEL_DEFAULT)

SISI_GAMBAR = 512      # sisi terpanjang setelah dikecilkan (hemat token & latensi)
BATAS_SARAN = 500      # potong saran yang terlalu panjang

SYSTEM = (
    "Kamu asisten penanganan pangan. Kamu menerima foto buah/sayur dan hasil klasifikasi "
    "dari model lain (segar/busuk + akurasi). Jawab HANYA dengan JSON berisi kunci:\n"
    '"jenis": nama buah/sayur jika kamu yakin, selain itu "tidak yakin";\n'
    '"sesuai": "ya", "tidak", atau "tidak yakin" (apakah foto tampak konsisten '
    "dengan klasifikasi tersebut);\n"
    '"saran": maksimal 3 kalimat Bahasa Indonesia, disesuaikan dengan jenis jika kamu yakin.\n'
    "Aturan: jangan mengarang detail yang tidak terlihat jelas di foto. "
    "Jangan menyatakan makanan 'pasti aman' atau 'pasti beracun'. "
    "Jika ragu, pilih 'tidak yakin'. Jangan sekadar menyetujui klasifikasi; "
    "nilai sendiri dari foto."
)

FOKUS = [
    "cara penyimpanan",
    "waktu terbaik untuk dikonsumsi",
    "pemanfaatan atau pengolahan",
    "kebersihan dan pemisahan dari bahan lain",
    "kehati-hatian sebelum dikonsumsi atau dibuang",
]

_client = None


def llm_tersedia():
    """True jika API key sudah di-set."""
    return bool(os.environ.get("GROQ_API_KEY"))


def _get_client():
    global _client
    if _client is None:
        # timeout 15 detik, tanpa retry otomatis agar GUI tidak menunggu lama
        _client = Groq(timeout=15.0, max_retries=0)
    return _client


def siapkan_gambar(path, sisi=SISI_GAMBAR):
    """Kecilkan gambar, ubah ke JPEG, kembalikan sebagai data URL base64."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((sisi, sisi))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def generate_rekomendasi(data_url, class_name, confidence):
    """
    Kembalikan dict {"jenis", "sesuai", "saran"} atau None jika gagal
    (offline, kuota habis/429, timeout, JSON rusak, dll).
    """
    prompt = (
        f"Klasifikasi model lain: {class_name} (akurasi {confidence:.1f}%).\n"
        f"Fokus saran kali ini: {random.choice(FOKUS)}."
    )
    try:
        resp = _get_client().chat.completions.create(
            model=MODEL,
            temperature=1.0,
            max_tokens=300,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        )

        # Catat pemakaian token nyata supaya Anda bisa mengukur konsumsi kuota
        usage = getattr(resp, "usage", None)
        if usage is not None:
            print(
                "Groq usage -> prompt:", getattr(usage, "prompt_tokens", "?"),
                "| completion:", getattr(usage, "completion_tokens", "?"),
                "| total:", getattr(usage, "total_tokens", "?"),
            )

        data = json.loads(resp.choices[0].message.content)

        jenis = str(data.get("jenis", "tidak yakin")).strip()[:40] or "tidak yakin"
        sesuai = str(data.get("sesuai", "tidak yakin")).strip().lower()
        if sesuai not in ("ya", "tidak", "tidak yakin"):
            sesuai = "tidak yakin"
        saran = str(data.get("saran", "")).strip()[:BATAS_SARAN]
        if not saran:
            return None

        return {"jenis": jenis, "sesuai": sesuai, "saran": saran}

    except Exception as e:
        print("Groq gagal:", type(e).__name__, e)
        return None
