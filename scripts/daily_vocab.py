import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
import requests

API_KEY = os.environ["GEMINI_API_KEY"]
VOCAB_FILE = "vocab.json"
FORCE_RUN = os.environ.get("FORCE_RUN", "false").lower() == "true"

MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

def cap_first(text: str) -> str:
    text = text.strip()
    return text[0].upper() + text[1:] if text else text

# 1. Đọc danh sách từ hiện có
with open(VOCAB_FILE, "r", encoding="utf-8") as f:
    vocab_list = json.load(f)

today_vn = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")

# 2. Chốt chặn: Hôm nay đã cập nhật rồi thì nghỉ (trừ khi bấm chạy tay)
already_updated = any(item.get("addedDate") == today_vn for item in vocab_list)
if already_updated and not FORCE_RUN:
    print(f"Vocab for {today_vn} already exists. Skipping.")
    sys.exit(0)

# Chuẩn hóa viết hoa chữ đầu cho toàn bộ từ cũ (dọn sạch lỡ có sót)
for item in vocab_list:
    if "word" in item:
        item["word"] = cap_first(item["word"])
    if "meaning" in item:
        item["meaning"] = cap_first(item["meaning"])

existing_words = {item["word"].lower() for item in vocab_list}

# 3. Gọi API tạo 5 từ mới
prompt = f"""
Generate 5 high-frequency TOEIC vocabulary words (CEFR B1-B2 level) for business, office, or technical contexts.
Do NOT include any of these existing words: {', '.join(list(existing_words)[-150:])}.
Return ONLY a JSON array of objects with exact keys:
"word", "ipa", "pos" (n/v/adj/adv), "meaning" (short Vietnamese meaning), "example" (1 natural TOEIC sentence), "topic" (Business/Finance/Operations/Tech).
"""

payload = {
    "contents": [{"parts": [{"text": prompt}]}],
    "generationConfig": {"responseMimeType": "application/json"}
}

raw_text = None
for model in MODELS:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={API_KEY}"
    for attempt in range(1, 4):
        try:
            print(f"Trying {model} (attempt {attempt})...")
            res = requests.post(url, json=payload, timeout=30)
            if res.status_code == 200:
                raw_text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
                print(f"Success with {model}!")
                break
            else:
                print(f"{model} failed with {res.status_code}: {res.text[:200]}")
                if res.status_code in (404, 400):
                    break
        except requests.RequestException as e:
            print(f"Request error on {model}: {e}")
        time.sleep(5)
    if raw_text:
        break

if not raw_text:
    raise RuntimeError("All models failed to generate vocabulary.")

new_words = json.loads(raw_text)

# 4. Lọc trùng, ép Uppercase chữ đầu và gắn ngày
added = 0
for item in new_words:
    w = cap_first(item.get("word", ""))
    if w and w.lower() not in existing_words:
        item["word"] = w
        item["meaning"] = cap_first(item.get("meaning", ""))
        item["addedDate"] = today_vn
        vocab_list.append(item)
        existing_words.add(w.lower())
        added += 1

if added > 0:
    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump(vocab_list, f, ensure_ascii=False, indent=2)
    print(f"Added {added} new words for {today_vn}.")