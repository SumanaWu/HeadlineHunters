import csv
import re
from urllib.parse import unquote, urlparse

def prepare_data(csv_path):
    texts = []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if i == 0 and row and row[0].strip().lower() == "url":
                continue
            url = row[0].strip() if row else ""
            segments = [s for s in urlparse(url).path.split("/") if s]
            tail = unquote(segments[-1]) if segments else ""
            tail = re.sub(r"\.(html?|shtml|php)$", "", tail, flags=re.I)
            words = [w for w in re.split(r"[-_]+", tail) if w and not re.search(r"\d", w)]
            texts.append(" ".join(words).lower())
    return texts, []
