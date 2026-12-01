import time
import torch
from jinja2 import Template
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# Reusable Jinja2 prompt template
PROMPT_TEMPLATE = Template("""
Rewrite the messy product notes below into a {{ tone }} tone.
Keep it concise (under 3 sentences) and preserve all factual specs.

Product Notes:
{{ notes }}
""".strip())

def main():
    print(f"Loading {MODEL_ID} on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,  # Cuts 1.5B model VRAM from ~6GB (fp32) down to ~3GB
        device_map="cuda",
    )

    messy_notes = "waterproof bluetooth speaker, 12hr battery, drops from 5ft ok, bass boost button, $49"
    tones = ["Luxury & Minimalist", "Energetic & Gen-Z", "Technical & B2B"]

    for tone in tones:
        prompt = PROMPT_TEMPLATE.render(tone=tone, notes=messy_notes)
        messages = [
            {"role": "system", "content": "You are an expert e-commerce copywriter."},
            {"role": "user", "content": prompt},
        ]

        # Format messages using the model's exact chat template
        formatted_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer([formatted_text], return_tensors="pt").to("cuda")

        start = time.time()
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=120,
                temperature=0.7,
                do_sample=True,
            )

        # Slice off the input prompt tokens so only the new reply is decoded
        new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True)

        print(f"\n--- Tone: {tone} ({time.time() - start:.2f}s) ---")
        print(reply.strip())

if __name__ == "__main__":
    main()