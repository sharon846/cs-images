import os
import torch
import requests
from io import BytesIO
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoProcessor, AutoModelForImageTextToText

app = FastAPI()

# Configuration
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

# Global model loading (loaded once at startup)
print("Loading model to GPU...")
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
).eval()

class ImageRequest(BaseModel):
    url: str

prompt = """
You are given an image of a course grade distribution.

Extract the following structured information from the image:

1. **Course code** (the numeric course identifier appearing at the top, e.g., 203.2020).
2. **Average grade** (the number next to "ממוצע").
3. **Grade distribution counts** for the following 10 bins:

   * 0–10
   * 11–20
   * 21–30
   * 31–40
   * 41–50
   * 51–60
   * 61–70
   * 71–80
   * 81–90
   * 91+

Return the result strictly in the following JSON format:

```json
{
  "course_code": "...",
  "average": ...,
  "bins": {
    "0-10": ...,
    "11-20": ...,
    "21-30": ...,
    "31-40": ...,
    "41-50": ...,
    "51-60": ...,
    "61-70": ...,
    "71-80": ...,
    "81-90": ...,
    "91+": ...
  }
}
```

If a bin has no visible bar, return 0 for that bin.
Numbers must be numeric (not strings).
"""

@app.get("/health")
def health_check():
    # Once the model is loaded into memory, this will return 200
    return {"status": "ready"}

@app.post("/extract")
async def extract_grades(request: ImageRequest):
    try:
        # Download image
        response = requests.get(request.url, timeout=10)
        image = Image.open(BytesIO(response.content)).convert("RGB")
        
        # Prepare Prompt (As per your original script)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
            ]
        }]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, temperature=0.0)

        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs["input_ids"], out)]
        decoded = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return {"data": decoded}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))