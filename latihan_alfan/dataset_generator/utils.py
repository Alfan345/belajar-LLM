import json
import re
import csv
from io import StringIO
from pathlib import Path

def parse_llm_output(output: str) -> list | dict:
    try:
        # langsung load JSON dari output
        data = json.loads(output)
        return data
    except json.JSONDecodeError:
        pass
    
    pattern = r"```json\s*(\[[\s\S]*?\])\s*```"
    match = re.search(pattern, output, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError:
            raise ValueError("JSON array yang ditemukan tidak valid.")
    else:
        raise ValueError("Tidak ditemukan JSON dalam output.")
    
def to_json(data: list | dict) -> str:
    try:
        return json.dumps(data, indent=4)
    except TypeError as e:
        raise ValueError( f"Data yang diberikan tidak dapat diubah menjadi JSON: {e}")
    
def to_csv(data: list | dict) -> str:
    if isinstance(data, dict):
        data = [data]
    elif not isinstance(data, list):
        raise ValueError("Data harus berupa list atau dict.")
    if not data:
        return ""
    
    all_keys = []
    for item in data:
        if isinstance(item, dict):
            all_keys.extend(item.keys())
        else:
            raise ValueError("Setiap item dalam list harus berupa dict.")
    headers = list(dict.fromkeys(all_keys))

    try:
        output = StringIO()
        writer = csv.DictWriter(output, fieldnames=headers)
        writer.writeheader()
        writer.writerows(data)
        
        return output.getvalue()
    except Exception as e:
        raise ValueError(f"Terjadi kesalahan saat mengubah data menjadi CSV: {e}")
    
def save_to_file (data: str, file_path: str) -> str:
    try:
        p = Path(file_path)
        extension = p.suffix.lower()
        if extension not in ['.json', '.csv']:
            raise ValueError(f"Extension {extension} tidak support. Gunakan .json atau .csv")
        
        # Write ke file
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(data)
        return file_path
    
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Gagal menyimpan file: {e}")