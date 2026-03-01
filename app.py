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
import re
from typing import List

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

def analyze_error(traceback_text: str) -> List[int]:
    """
    Extract line numbers safely.
    Always return at least one line number.
    """

    matches = re.findall(r'File "<string>", line (\d+)', traceback_text)

    if matches:
        # Return only the LAST match (actual error line)
        return [int(matches[-1])]

    # Fallback generic
    generic = re.findall(r'line (\d+)', traceback_text)
    if generic:
        return [int(generic[-1])]

    # Absolute fallback
    return [1]

# ---------- ENDPOINT ----------

@app.post("/code-interpreter", response_model=CodeResponse)
def run_code(request: CodeRequest):

    try:
        execution = execute_python_code(request.code)

        if execution["success"]:
            return CodeResponse(error=[], result=execution["output"])

        else:
            error_lines = analyze_error(execution["output"])

            return CodeResponse(
                error=error_lines,
                result=execution["output"]
            )

    except Exception as e:
        return CodeResponse(
            error=[1],
            result=str(e)
        )