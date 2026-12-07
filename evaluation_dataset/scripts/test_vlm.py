
import os
import base64
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

image_path = Path("evaluation_dataset/real_cvs/dev/rendered/cv2_page_1.png")
with open(image_path, "rb") as image_file:
    image_base64 = base64.b64encode(image_file.read()).decode("utf-8")

response = client.chat.completions.create(
    model="nvidia/nemotron-3.5-super-vl:free",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": """
                    Analyze this CV image.

                    Extract:
                    - Professional experiences (title, company, dates)
                    - Education (degree, institution, dates)
                    - Skills
                    - Languages

                    Return structured JSON only.
                    Do not invent missing information.
                    """
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_base64}"
                    }
                }
            ]
        }
    ],
    temperature=0,
    max_tokens=4000
)

print(response.choices[0].message.content)
