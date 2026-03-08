import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

app = FastAPI()
load_dotenv()

# Configuration
MODEL_ID = "qwen/qwen3-vl-8b-instruct"
NOVITA_BASE_URL = "https://api.novita.ai/openai"
NOVITA_API_KEY = os.environ.get("notiva_ai_key") or os.environ.get("NOVITA_API_KEY")

class ImageRequest(BaseModel):
    url: str

prompt = """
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

4. grade distribution bins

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

IMPORTANT:

If the y-axis does not start at 0, the minimum possible value is the lowest y-axis tick.

Example:

If the lowest tick is 1, then bins with no visible bar should be interpreted as **1**, not 0.

Only return 0 if the y-axis baseline is clearly 0.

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

@app.get("/health")
def health_check():
    return {"status": "ready"}

@app.post("/extract")
async def extract_grades(request: ImageRequest):
    try:
        if not NOVITA_API_KEY:
            raise HTTPException(
                status_code=500,
                detail="Novita API key is missing. Set `notiva_ai_key` or `NOVITA_API_KEY`.",
            )

        client = OpenAI(
            base_url=NOVITA_BASE_URL,
            api_key=NOVITA_API_KEY,
        )

        completion = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": request.url,
                                "detail": "high",
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=512,
            stream=False,
        )

        if not completion.choices:
            raise HTTPException(status_code=502, detail="No choices returned by Novita API.")

        decoded = completion.choices[0].message.content or ""
        usage = completion.usage

        print(f"Model output: {decoded}")
        print(
            "Token usage: "
            f"prompt={getattr(usage, 'prompt_tokens', 0) or 0}, "
            f"completion={getattr(usage, 'completion_tokens', 0) or 0}, "
            f"total={getattr(usage, 'total_tokens', 0) or 0}"
        )

        return {
            "data": decoded,
            "usage": {
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(usage, "total_tokens", 0) or 0,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
