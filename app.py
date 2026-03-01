from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from io import StringIO
import sys
import traceback
import os
from dotenv import load_dotenv
from openai import OpenAI
import json

# Load environment variables
load_dotenv()

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OpenAI client via AI Pipe
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")
)

# ---------- MODELS ----------

class CodeRequest(BaseModel):
    code: str

class CodeResponse(BaseModel):
    error: List[int]
    result: str

class ErrorSchema(BaseModel):
    error_lines: List[int]

# ---------- TOOL FUNCTION ----------

def execute_python_code(code: str) -> dict:
    old_stdout = sys.stdout
    sys.stdout = StringIO()

    try:
        exec(code)
        output = sys.stdout.getvalue()
        return {"success": True, "output": output}

    except Exception:
        output = traceback.format_exc()
        return {"success": False, "output": output}

    finally:
        sys.stdout = old_stdout

# ---------- AI ANALYSIS ----------

def analyze_error_with_ai(code: str, tb: str) -> List[int]:

    prompt = f"""
You are a Python error analyzer.

Given the code and traceback below,
return ONLY valid JSON in this format:

{{ "error_lines": [line_numbers] }}

CODE:
{code}

TRACEBACK:
{tb}
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "Return only JSON."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    content = response.choices[0].message.content

    data = json.loads(content)

    validated = ErrorSchema(**data)

    return validated.error_lines

# ---------- ENDPOINT ----------

@app.post("/code-interpreter", response_model=CodeResponse)
def run_code(request: CodeRequest):

    execution = execute_python_code(request.code)

    if execution["success"]:
        return CodeResponse(error=[], result=execution["output"])

    else:
        error_lines = analyze_error_with_ai(
            request.code,
            execution["output"]
        )

        return CodeResponse(
            error=error_lines,
            result=execution["output"]
        )