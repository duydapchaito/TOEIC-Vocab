import json
import os
import time
from datetime import datetime, timezone, timedelta
import requests

API_KEY = os.environ["GEMINI_API_KEY"]
VOCAB_FILE = "vocab.json"

# Danh sách model ưu tiên: con đầu quá tải thì tự động rớt xuống con sau
MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

# 1. Đọc danh sách từ hiện có
with open(VOCAB_FILE, "r", encoding="utf-8") as f:
    vocab_list = json.load(f)

existing_words = {item["word"].lower() for item in vocab_list}
today_vn = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d")

# 2. Prompt yêu cầu 5 từ TOEIC B1-B2 không trùng lặp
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

# 3. Gọi API có cơ chế Retry + Fallback
raw_text = None
for model in MODELS:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={API_KEY}"
    for attempt in range(1, 4):  # Thử tối đa 3 lần mỗi model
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
                    break  # Sai model/request thì bỏ qua model này luôn, khỏi retry
        except requests.RequestException as e:
            print(f"Request error on {model}: {e}")
        time.sleep(5)  # Đợi 5 giây rồi thử lại
    if raw_text:
        break

if not raw_text:
    raise RuntimeError("All models failed to generate vocabulary.")

new_words = json.loads(raw_text)

# 4. Lọc trùng và gắn ngày thêm
added = 0
for item in new_words:
    w = item.get("word", "").strip()
    if w and w.lower() not in existing_words:
        item["word"] = w[0].upper() + w[1:]
        item["addedDate"] = today_vn
        vocab_list.append(item)
        existing_words.add(w.lower())
        added += 1

if added > 0:
    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump(vocab_list, f, ensure_ascii=False, indent=2)
    print(f"Added {added} new words for {today_vn}.")