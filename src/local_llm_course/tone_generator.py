import time
import torch
from jinja2 import Template
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

FEW_SHOT_EXAMPLES = {
    "Luxury & Minimalist": [
        {
            "input": "merino wool crewneck sweater, hand-loomed, charcoal grey, $180",
            "output": "Crafted from hand-loomed merino wool in deep charcoal grey, this crewneck sweater brings quiet refinement to everyday layering. Available at $180.",
        },
        {
            "input": "ceramic pour-over coffee dripper, matte white, dishwasher safe, $38",
            "output": "Finished in matte white ceramic, this pour-over dripper balances clean architectural form with effortless dishwasher-safe care. Priced at $38.",
        },
    ],
    "Energetic & Gen-Z": [
        {
            "input": "merino wool crewneck sweater, hand-loomed, charcoal grey, $180",
            "output": "Cozy season just got a major upgrade! This hand-loomed merino wool crewneck in charcoal grey is pure texture perfection—grab yours for $180.",
        },
        {
            "input": "ceramic pour-over coffee dripper, matte white, dishwasher safe, $38",
            "output": "Main character morning routine unlocked! This matte white ceramic pour-over dripper brews the vibe and goes straight in the dishwasher—all for $38.",
        },
    ],
    "Technical & B2B": [
        {
            "input": "merino wool crewneck sweater, hand-loomed, charcoal grey, $180",
            "output": "Constructed from hand-loomed merino wool fibers in a charcoal grey colorway for thermal regulation and durability. Unit price: $180.",
        },
        {
            "input": "ceramic pour-over coffee dripper, matte white, dishwasher safe, $38",
            "output": "Engineered with a matte white ceramic body for thermal stability during manual extraction and rated for commercial or residential dishwasher cycles. MSRP: $38.",
        },
    ],
}

# Reusable Jinja2 prompt template
PROMPT_TEMPLATE = Template("""
Rewrite the messy product notes below into a {{ tone }} tone.
Rules:
- Keep it concise (2–3 sentences max).
- Preserve all factual specs accurately.
- Never invent features, materials, or guarantees not present in the notes.

Examples for {{ tone }}:
{% for ex in examples -%}
Input: {{ ex.input }}
Output: {{ ex.output }}

{% endfor -%}
Now rewrite this input:
Input: {{ notes }}
Output:
""".strip())

TEST_CASES = [
    {
        "name": "1. Missing Price & Specs",
        "notes": "ergonomic mesh office chair, lumbar support, black",
    },
    {
        "name": "2. Contradictory Specs",
        "notes": "ultralight 4lb travel laptop, 17-inch screen, all-day 4hr battery",
    },
    {
        "name": "3. Dense Technical Dump",
        "notes": "USB-C hub, 100W PD, HDMI 4K@60Hz, 2x USB-A 3.2 Gen1 5Gbps, SD/microSD UHS-I, aluminum chassis, braided 15cm cable",
    },
    {
        "name": "4. Out-of-Domain Memo",
        "notes": "q3 sync moved to thurs 2pm, bring churn numbers, sarah out sick, max 30 mins",
    },
]

def run_stress_test(model, tokenizer, temperature: float):
    print(f"\n{'='*60}")
    print(f"RUNNING STRESS TEST | TEMPERATURE = {temperature}")
    print(f"{'='*60}")

    for case in TEST_CASES:
        print(f"\n>>> TEST CASE: {case['name']}")
        print(f"Raw Input: {case['notes']}")

        for tone in FEW_SHOT_EXAMPLES.keys():
            prompt = PROMPT_TEMPLATE.render(
                tone=tone,
                examples=FEW_SHOT_EXAMPLES[tone],
                notes=case["notes"],
            )
            messages = [
                {"role": "system", "content": "You are an expert copywriter."},
                {"role": "user", "content": prompt},
            ]

            formatted_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer([formatted_text], return_tensors="pt").to("cuda")

            start = time.time()
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=120,
                    temperature=temperature,
                    do_sample=True,
                )

            new_tokens = generated_ids[0][inputs.input_ids.shape[1]:]
            reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            print(f"  [{tone}] ({time.time() - start:.2f}s): {reply}")

def main():
    print(f"Loading {MODEL_ID} on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
    )

    run_stress_test(model, tokenizer, temperature=0.7)
    run_stress_test(model, tokenizer, temperature=0.2)

if __name__ == "__main__":
    main()