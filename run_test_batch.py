import argparse
import base64
import json
import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

MODEL_ID = "qwen/qwen3.5-122b-a10b"
BASE_URL = "https://api.novita.ai/openai"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

PROMPT = """
You are given a screenshot of a university course grade distribution page in Hebrew.

The screenshot may appear in two formats:

FORMAT A — Histogram  
Bars represent counts of students in grade ranges.

FORMAT B — Table  
Two rows appear:
Row 1 = grade bins  
Row 2 = number of students in each bin.

Your task is to extract structured data from the screenshot.

------------------------------------------------

FIELDS TO EXTRACT

1. course_code

The course code is a numeric identifier like:

203.2020
214.1100
203.1820

Sometimes it appears embedded inside other characters such as:

01א203.2020

Extract only the numeric portion.

If the course code is not visible, return null.

------------------------------------------------

2. average

Look for the Hebrew label:

ממוצע

Extract the number next to it.

Example:

ממוצע: 52.195

If the average is not visible, return null.

------------------------------------------------

3. publication_date

Look for the Hebrew label:

תאריך

Extract the date next to it.

Example:

תאריך: 10/03/2025

Return the date exactly as it appears in the image (DD/MM/YYYY).

If the date is not visible, return null.

------------------------------------------------

4. baseline_value

Look at the y-axis (vertical axis) of the histogram.
Identify the lowest number marked on this axis.
- If the lowest visible y-axis tick is 1, the baseline is 1.
- If the lowest visible y-axis tick is 0, the baseline is 0.
- If the image is a table instead of a histogram, return 0.

------------------------------------------------

5. grade distribution bins

Always return the following bins:

0-10  
11-20  
21-30  
31-40  
41-50  
51-60  
61-70  
71-80  
81-90  
91+

Important:

The final bin may appear as:

91-100  
or  
91 <

Both correspond to **91+**.

------------------------------------------------

READING VALUES FROM TABLE FORMAT

If the screenshot shows a table:

Row 1 = bins  
Row 2 = counts

Directly map the numbers.

Example:

0-10 | 11-20 | 21-30  
2    | 3     | 4

Means:

0-10 = 2  
11-20 = 3  
21-30 = 4

------------------------------------------------

READING VALUES FROM HISTOGRAM FORMAT

Bars represent counts.

Use the y-axis tick marks to determine the bar height.

IMPORTANT BASELINE RULE:
The value of any empty bin (where no bar is visible at all) is EXACTLY EQUAL to the `baseline_value` you extracted above. 

Example:
If `baseline_value` is 1, then a bin with no visible bar must be interpreted as **1**, not 0.
Only return 0 for an empty bin if the `baseline_value` is clearly 0.

All bin values must be integers.

------------------------------------------------

OUTPUT FORMAT

Return only valid JSON.

No markdown.
No explanations.

Schema:

{
  "course_code": "string or null",
  "average": number or null,
  "publication_date": "string or null",
  "baseline_value": integer,
  "bins": {
    "0-10": integer,
    "11-20": integer,
    "21-30": integer,
    "31-40": integer,
    "41-50": integer,
    "51-60": integer,
    "61-70": integer,
    "71-80": integer,
    "81-90": integer,
    "91+": integer
  }
}

------------------------------------------------

STRICT RULES

Always return all keys.

Never omit bins.

If a field cannot be read:
- course_code = null
- average = null
- publication_date = null

Never output anything outside the JSON.
Never return an empty response.
"""


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\-.]+", "_", name, flags=re.UNICODE).strip("._")
    return cleaned or "image"


def detect_mime(ext: str) -> str:
    mapping = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    return mapping.get(ext.lower(), "application/octet-stream")


def image_to_data_url(path: Path) -> str:
    raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    mime = detect_mime(path.suffix)
    return f"data:{mime};base64,{encoded}"


def gather_images(test_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in test_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(p)
    files.sort()
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Novita VLM extraction on test images.")
    parser.add_argument("--test-dir", default="test", help="Directory containing test images.")
    parser.add_argument("--results-dir", default="results", help="Directory for per-image output folders.")
    parser.add_argument("--sleep-seconds", type=float, default=5.0, help="Delay between API calls.")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens.")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("notiva_ai_key") or os.environ.get("NOVITA_API_KEY")
    if not api_key:
        raise RuntimeError("Missing API key. Set `notiva_ai_key` or `NOVITA_API_KEY` in .env.")

    test_dir = Path(args.test_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    if not test_dir.exists():
        raise RuntimeError(f"Test directory not found: {test_dir}")

    images = gather_images(test_dir)
    if not images:
        raise RuntimeError(f"No image files found under: {test_dir}")

    results_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=BASE_URL, api_key=api_key)

    total = len(images)
    for idx, image_path in enumerate(images, start=1):
        relative_src = image_path.relative_to(test_dir)
        folder_name = f"{idx:03d}_{safe_name(image_path.stem)}"
        item_dir = results_dir / folder_name
        item_dir.mkdir(parents=True, exist_ok=True)

        copied_name = f"source{image_path.suffix.lower()}"
        copied_path = item_dir / copied_name
        shutil.copy2(image_path, copied_path)

        response_payload: dict = {
            "index": idx,
            "total": total,
            "source_relative_path": str(relative_src).replace("\\", "/"),
            "source_filename": image_path.name,
            "model": MODEL_ID,
            "max_tokens": args.max_tokens,
            "requested_at_utc": datetime.now(timezone.utc).isoformat(),
            "data": None,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": None,
        }

        try:
            data_url = image_to_data_url(image_path)
            completion = client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ],
                temperature=0.0,
                max_tokens=args.max_tokens,
                stream=False,
            )

            print(completion.choices)
            text_output = completion.choices[0].message.content if completion.choices else ""
            usage = completion.usage
            response_payload["data"] = text_output
            response_payload["usage"] = {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            }
            print(f"[{idx}/{total}] OK {relative_src}")
        except Exception as exc:
            response_payload["error"] = str(exc)
            print(f"[{idx}/{total}] ERROR {relative_src}: {exc}")

        (item_dir / "result.json").write_text(
            json.dumps(response_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if idx < total:
            time.sleep(args.sleep_seconds)

    print(f"Done. Wrote {total} result folders to: {results_dir}")


if __name__ == "__main__":
    main()
