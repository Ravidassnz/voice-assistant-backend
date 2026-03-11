import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Google Gemini
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    print("WARNING: GEMINI_API_KEY environment variable not set.")
else:
    genai.configure(api_key=gemini_api_key)

# The model we want to use. gemini-1.5-flash is extremely fast and great for quick text tasks.
model = genai.GenerativeModel('gemini-1.5-flash', system_instruction=\"\"\"
You are a helpful, concise virtual assistant living inside the user's earbuds. 
Keep your answers very brief and conversational, as they will be spoken aloud to the user.
Do not use markdown formatting like asterisks or bullet points, as they do not sound good when spoken by a text-to-speech engine. 
Get straight to the point.
\"\"\")

app = FastAPI(title="Voice Assistant Backend")

# We define the data structure we expect from the iPhone
class ChatRequest(BaseModel):
    text: str

class ChatResponse(BaseModel):
    reply: str

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not request.text:
         raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    try:
        # Generate the response using Gemini
        response = model.generate_content(request.text)
        reply_text = response.text.strip()
        
        # We also want to strip out any errant markdown just in case the model forgets.
        reply_text = reply_text.replace("*", "").replace("#", "")
        
        return ChatResponse(reply=reply_text)
    except Exception as e:
        print(f"Error calling Gemini: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate response")

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Voice Assistant Backend is running!"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
