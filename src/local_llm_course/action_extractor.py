import json
import re
import time
from typing import Literal, Optional
import torch
from pydantic import BaseModel, Field, ValidationError, field_validator
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# 1. Define the strict Pydantic Schema
class ActionItem(BaseModel):
    task: str = Field(description="Clear description of the action item")
    owner: Optional[str] = Field(default=None, description="Person assigned, or null if unassigned")
    deadline: Optional[str] = Field(default=None, description="Due date or timeframe, or null if none")
    priority: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Urgency level: must be 'low', 'medium', or 'high'. Use 'medium' if not explicitly stated.",
    )

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: str) -> str:
        """Normalize common 1.5B model phrasing before strict Literal validation."""
        if not isinstance(value, str):
            return "medium"
        cleaned = value.strip().lower()
        mapping = {
            "not specified": "medium",
            "none": "medium",
            "n/a": "medium",
            "normal": "medium",
            "urgent": "high",
            "critical": "high",
        }
        return mapping.get(cleaned, cleaned)

class MeetingSummary(BaseModel):
    topic: str = Field(description="Main subject of the note or meeting")
    decisions: list[str] = Field(default_factory=list, description="Key decisions finalized")
    action_items: list[ActionItem] = Field(default_factory=list, description="List of extracted tasks")

def clean_json_response(raw_text: str) -> str:
    """Strip markdown ```json fences if the model adds them despite instructions."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()

def generate_raw(model, tokenizer, messages: list[dict]) -> str:
    formatted_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([formatted_text], return_tensors="pt").to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.1,  # Very low temp for strict syntax adherence
            do_sample=True,
        )

    new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

def extract_with_retry(model, tokenizer, messy_text: str, max_retries: int = 2) -> MeetingSummary:
    schema_json = json.dumps(MeetingSummary.model_json_schema(), indent=2)

    system_prompt = (
        "You are a precise data extraction engine. Extract structured information from the input.\n"
        "RULES:\n"
        "- Return ONLY valid JSON matching the exact schema below.\n"
        "- Do NOT wrap the output in markdown code blocks (no ```json).\n"
        "- Do NOT invent owners, dates, or facts not present in the text; use null if missing.\n\n"
        f"JSON SCHEMA:\n{schema_json}"
    )

    few_shot_input = (
        "Product sync: We decided to launch v2 on Monday. "
        "Maya will finalize the release notes by tomorrow (high priority). "
        "Someone needs to check staging logs."
    )
    few_shot_output = json.dumps({
        "topic": "Product sync",
        "decisions": ["Launch v2 on Monday"],
        "action_items": [
            {
                "task": "Finalize the release notes",
                "owner": "Maya",
                "deadline": "tomorrow",
                "priority": "high",
            },
            {
                "task": "Check staging logs",
                "owner": None,
                "deadline": None,
                "priority": "medium",
            },
        ],
    })

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Extract structured data from:\n{few_shot_input}"},
        {"role": "assistant", "content": few_shot_output},
        {"role": "user", "content": f"Extract structured data from:\n{messy_text}"},
    ]

    for attempt in range(1, max_retries + 2):
        start = time.time()
        raw_output = generate_raw(model, tokenizer, messages)
        cleaned_output = clean_json_response(raw_output)

        try:
            # Validate directly into a typed Python object
            validated_data = MeetingSummary.model_validate_json(cleaned_output)
            print(f"✅ Validated on attempt {attempt} ({time.time() - start:.2f}s)")
            return validated_data

        except ValidationError as err:
            print(f"⚠️ Attempt {attempt} failed validation ({time.time() - start:.2f}s):")
            print(f"   Error: {err.errors()[0]['msg']} at {err.errors()[0]['loc']}")

            if attempt > max_retries:
                raise RuntimeError(f"Failed after {max_retries + 1} attempts. Last output:\n{raw_output}")

            # Feed the bad JSON + exact Pydantic error back into conversation history
            messages.append({"role": "assistant", "content": raw_output})
            messages.append({
                "role": "user",
                "content": (
                    f"Your JSON failed schema validation with this error:\n{err}\n\n"
                    "Return ONLY the corrected, valid JSON object with no extra text."
                ),
            })

def main():
    print(f"Loading {MODEL_ID} on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
    )

    sample_transcript = (
        "Quick Q3 ops sync: We agreed to freeze new ad spend on TikTok until ROAS improves. "
        "Arnab will audit the checkout funnel drop-off by Friday (high priority). "
        "Someone needs to update the return policy FAQ before next month, no owner picked yet. "
        "Sarah is out sick today so we pushed vendor negotiations to Tuesday."
    )

    result = extract_with_retry(model, tokenizer, sample_transcript)
    print("\n--- FINAL VALIDATED PYTHON OBJECT ---")
    print(result.model_dump_json(indent=2))

if __name__ == "__main__":
    main()