import os
from typing import List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Define your desired output schema using Pydantic
class KeyInsight(BaseModel):
    point: str = Field(description="Summary of the main insight or takeaway")
    sentiment: str = Field(description="Sentiment: Positive, Neutral, or Negative")

class TextAnalysis(BaseModel):
    summary: str = Field(description="A concise 1-2 sentence summary")
    insights: List[KeyInsight] = Field(description="List of key points extracted")
    confidence_score: float = Field(ge=0.0, le=1.0, description="Confidence score from 0.0 to 1.0")

# 2. Initialize the clien
client = genai.Client()

# 3. Request structured output by passing the Pydantic class to response_schema
prompt = """
Analyze this customer feedback:
"The battery life on this laptop easily lasts me through an entire 8-hour workday, 
and the keyboard feels great. However, the trackpad occasionally lags when using 
multi-finger gestures, which is frustrating."
"""

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=prompt,
    config=types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=TextAnalysis,  # Pydantic model passed directly
        temperature=0.1,
    ),
)

# 4. Parse the returned JSON directly into an instantiated Pydantic object
analysis: TextAnalysis = TextAnalysis.model_validate_json(response.text)

# Access typed attributes with IDE autocompletion and type safety
print(f"Summary: {analysis.summary}\n")
print(f"Confidence: {analysis.confidence_score}\n")
for item in analysis.insights:
    print(f"- [{item.sentiment}] {item.point}")