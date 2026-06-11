from dotenv import load_dotenv
import os
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

try:
    from utils import parse_llm_output
except ImportError:
    from latihan_alfan.dataset_generator.utils import parse_llm_output

load_dotenv()

system_prompt = """Kamu adalah generator dataset sintetis profesional.
 Tugasmu menghasilkan data yang realistis, bervariasi,
 dan dalam format yang diminta.
 SELALU return data dalam format JSON array.
 JANGAN tambahkan penjelasan apapun, hanya JSON.
 """

def build_user_prompt(topic, samples, column):
    kolom_info = f"- Kolom yang HARUS ada: {column}" if column else \
                 "- Tentukan kolom yang paling relevan untuk topik ini"
    return f"""Buat dataset sintetis dengan spesifikasi berikut:
- Topik: {topic}
- Jumlah baris: {samples}
{kolom_info}
- Data harus realistis, bervariasi, tidak monoton
- Gunakan nilai yang masuk akal (bukan placeholder seperti 'value1')

Return HANYA JSON array, format:
[
  {{"kolom1": "nilai1", "kolom2": "nilai2"}},
  {{"kolom1": "nilai2", "kolom2": "nilai3"}}
]"""

def generate_via_api(topic, samples, column, model_choice):
    if not isinstance(samples, int):
        raise ValueError("Jumlah samples harus berupa integer.")
    if samples < 1:
        raise ValueError("Jumlah samples minimal 1 baris.")
    if samples > 100:
        raise ValueError("Jumlah samples maksimal 100 baris.")
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("Topik tidak boleh kosong.")
    if len(topic) > 500:
        raise ValueError("Topik terlalu panjang.")
    if column is not None and len(str(column)) > 500:
        raise ValueError("Kolom terlalu panjang.")

    if model_choice == "Groq (Llama)":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY belum diset.")
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=30.0,
        )
        model = "llama-3.3-70b-versatile"
    else:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY belum diset.")
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=30.0,
        )
        model = "google/gemini-2.5-flash-lite"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": build_user_prompt(topic, samples, column) }
    ]

    try:
        max_tokens = min(2000, max(500, samples * 30))
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.8,
        )

        raw_output = response.choices[0].message.content
        if not raw_output:
            raise ValueError("Response API tidak berisi konten JSON.")

        parsed_output = parse_llm_output(raw_output)
        if not isinstance(parsed_output, list):
            raise ValueError("Response API harus berupa JSON array.")

        return parsed_output
    except APITimeoutError as e:
        raise TimeoutError("Request ke API melebihi batas waktu 30 detik.") from e
    except RateLimitError as e:
        raise RuntimeError("Rate limit API tercapai. Coba lagi nanti.") from e
    except APIConnectionError as e:
        raise ConnectionError("Gagal terhubung ke API.") from e
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Response API tidak valid: {e}") from e

 
