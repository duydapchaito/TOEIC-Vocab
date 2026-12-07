import json
import os
from datetime import datetime, timezone, timedelta
import requests

API_KEY = os.environ["GEMINI_API_KEY"]
VOCAB_FILE = "vocab.json"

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

url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={API_KEY}"
payload = {
    "contents": [{"parts": [{"text": prompt}]}],
    "generationConfig": {"responseMimeType": "application/json"}
}

res = requests.post(url, json=payload, timeout=30)
res.raise_for_status()
raw_text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
new_words = json.loads(raw_text)

# 3. Lọc trùng và gắn ngày thêm
added = 0
for item in new_words:
    w = item.get("word", "").strip()
    if w and w.lower() not in existing_words:
        item["addedDate"] = today_vn
        vocab_list.append(item)
        existing_words.add(w.lower())
        added += 1

if added > 0:
    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump(vocab_list, f, ensure_ascii=False, indent=2)
    print(f"Added {added} new words for {today_vn}.")