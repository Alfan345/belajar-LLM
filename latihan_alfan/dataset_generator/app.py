import gradio as gr
from api_generator import generate_via_api
from utils import to_csv, save_to_file, to_json
import pandas as pd
from datetime import datetime
import tempfile
import os
import time
import threading

API_MODELS = ["Groq (Llama)", "OpenRouter (Gemini)", "Gemini (OpenRouter)"]

RATE_LIMIT_WINDOW_SECONDS = 10 * 60
RATE_LIMIT_MAX_REQUESTS = 5
_rate_limit_lock = threading.Lock()
_rate_limit_store = {}


def _get_client_ip(request):
    if request is None:
        return "anonymous"

    client = getattr(request, "client", None)
    if client is None:
        return "anonymous"

    host = getattr(client, "host", None)
    if host:
        return host

    return str(client)


def _check_rate_limit(client_id):
    now = time.time()

    with _rate_limit_lock:
        request_times = _rate_limit_store.get(client_id, [])
        request_times = [timestamp for timestamp in request_times if now - timestamp < RATE_LIMIT_WINDOW_SECONDS]

        if len(request_times) >= RATE_LIMIT_MAX_REQUESTS:
            raise ValueError("Terlalu banyak request. Coba lagi beberapa menit lagi.")

        request_times.append(now)
        _rate_limit_store[client_id] = request_times

def generate_dataset(
    mode,
    api_model,      
    topik,          
    jumlah,         
    kolom,         
    format_output, 
    local_model=None,
    request=None,
):
    # Validasi input
    if not topik.strip():
        return None, "Topik tidak boleh kosong!", "", None

    jumlah = min(int(jumlah), 100)
    _check_rate_limit(_get_client_ip(request))

    if mode != "API":
        return None, "Mode Local Model belum diaktifkan.", "", None

    if api_model not in API_MODELS:
        return None, "Model API tidak valid.", "", None

    try:
        data = None

        # Generate berdasarkan mode
        if mode == "API":
            data = generate_via_api(topik, jumlah, kolom or None, api_model)

        if not data:
            return None, " Data kosong, coba lagi!", "", None

        # Buat DataFrame untuk preview
        df = pd.DataFrame(data)

        # Buat string output
        if format_output == "JSON":
            raw_text = to_json(data)
        else:
            raw_text = to_csv(data)

        # Simpan file untuk download
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename  = f"dataset_{topik[:20].replace(' ', '_')}_{timestamp}"
        temp_dir = tempfile.gettempdir()
        filepath = save_to_file(raw_text, f"{temp_dir}/{filename}.{format_output.lower()}")

        status = f"Berhasil generate {len(data)} baris data!"
        return df, status, raw_text, filepath

    except ValueError as e:
        return None, f"Error parsing: {str(e)}", "", None
    except Exception as e:
        return None, f"Error: {str(e)}", "", None
    
with gr.Blocks(title="Synthetic Dataset Generator") as ui:

    gr.Markdown("# Synthetic Dataset Generator")
    gr.Markdown("Generate dataset sintetis untuk training & pemodelan ML")

    with gr.Row():

        # kolom kiri: input form
        with gr.Column(scale=1):
            gr.Markdown("### Konfigurasi")

            mode = gr.Radio(
                choices=["API", "Local Model"],
                value="API",
                label="Mode Generate"
            )

            # API model selector (tampil jika mode=API)
            api_model = gr.Dropdown(
                choices=["Groq (Llama)", "Gemini (OpenRouter)"],
                value="Groq (Llama)",
                label="Pilih API Model",
                visible=True
            )

            gr.Markdown("### Spesifikasi Dataset")

            topik = gr.Textbox(
                label="Deskripsi Dataset",
                placeholder="Contoh: loan approval data untuk bank di Indonesia",
                lines=3
            )

            jumlah = gr.Slider(
                minimum=5,
                maximum=100,
                value=20,
                step=5,
                label="Jumlah Baris"
            )

            kolom = gr.Textbox(
                label="Kolom Spesifik (opsional)",
                placeholder="Contoh: nama, usia, pendapatan, status_pinjaman",
                lines=2
            )

            format_output = gr.Radio(
                choices=["JSON", "CSV"],
                value="JSON",
                label="Format Output"
            )

            generate_btn = gr.Button(
                "Generate Dataset",
                variant="primary",
                size="lg"
            )

        # kolom kanan: hasil output
        with gr.Column(scale=2):
            gr.Markdown("### Hasil")

            status_text = gr.Textbox(
                label="Status",
                interactive=False
            )

            preview_table = gr.DataFrame(
                label="Preview Data",
                interactive=False
            )

            raw_output = gr.Textbox(
                label="Raw Output (JSON/CSV)",
                lines=15,
                interactive=False
            )

            download_btn = gr.File(
                label="Download File"
            )

    # contoh topik
    gr.Markdown("### Contoh Topik")
    gr.Examples(
        examples=[
            ["API", "Groq (Llama)", "loan approval data untuk bank",
             20, "nama, usia, pendapatan_bulanan, jumlah_pinjaman, status_pinjaman", "JSON"],
            ["API", "Groq (Llama)", "revenue perusahaan e-commerce per kuartal",
             15, "nama_perusahaan, kuartal, tahun, revenue, profit_margin", "CSV"],
            ["API", "Groq (Llama)", "rating dan ulasan buku fiksi",
             25, "judul, penulis, genre, rating, jumlah_halaman, harga", "JSON"],
            ["API", "Groq (Llama)", "data pasien rumah sakit",
             20, "id_pasien, usia, jenis_kelamin, diagnosis, lama_rawat, biaya", "CSV"],
        ],
        inputs=[mode, api_model, topik, jumlah, kolom, format_output]
    )

    # ── Event Handlers ─────────────────────────────────────

    # Toggle visibility berdasarkan mode
    def toggle_mode(selected_mode):
        return gr.update(visible=selected_mode == "API")

    mode.change(
        toggle_mode,
        inputs=mode,
        outputs=[api_model]
    )

    # Generate button
    generate_btn.click(
        generate_dataset,
        inputs=[mode, api_model, topik,
                jumlah, kolom, format_output],
        outputs=[preview_table, status_text, raw_output, download_btn]
    )

launch_kwargs = {
    "analytics_enabled": False,
}

basic_auth_user = os.getenv("GRADIO_AUTH_USER")
basic_auth_pass = os.getenv("GRADIO_AUTH_PASS")
if basic_auth_user and basic_auth_pass:
    launch_kwargs["auth"] = (basic_auth_user, basic_auth_pass)

ui.launch(**launch_kwargs)
