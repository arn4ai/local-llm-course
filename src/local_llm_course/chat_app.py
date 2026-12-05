from threading import Thread
import streamlit as st
import torch
from jinja2 import Template
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

st.set_page_config(page_title="Project 1: Tone & Copy Lab", page_icon="🧪", layout="wide")
st.title("🧪 Project 1: Few-Shot Tone & Copy Lab")

# 1. Cache the model & tokenizer in GTX 1050 Ti VRAM
@st.cache_resource(show_spinner="Loading Qwen2.5-1.5B into GTX 1050 Ti VRAM...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
    )
    return tokenizer, model

tokenizer, model = load_model()


# 2. Few-Shot Prompt Template & Examples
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

TEST_TOPICS = {
    "Custom Input (Type Below)": "",
    "1. Missing Price & Specs (Office Chair)": "ergonomic mesh office chair, lumbar support, black",
    "2. Contradictory Specs (4lb Laptop)": "ultralight 4lb travel laptop, 17-inch screen, all-day 4hr battery",
    "3. Dense Technical Dump (USB-C Hub)": "USB-C hub, 100W PD, HDMI 4K@60Hz, 2x USB-A 3.2 Gen1 5Gbps, SD/microSD UHS-I, aluminum chassis, braided 15cm cable",
    "4. Out-of-Domain Memo (Q3 Sync)": "q3 sync moved to thurs 2pm, bring churn numbers, sarah out sick, max 30 mins",
    "5. Standard Product (Bluetooth Speaker)": "waterproof bluetooth speaker, 12hr battery, drops from 5ft ok, bass boost button, $49",
}

# 3. Left Sidebar Controls (Tone, Temperature, & Preset Test Topics)
with st.sidebar:
    st.header("⚙️ Experiment Controls")
    tone = st.selectbox("Target Tone", list(FEW_SHOT_EXAMPLES.keys()))
    temperature = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=1.0,
        value=0.2,
        step=0.1,
        help="Lower (0.1–0.3) = strict & factual; Higher (0.7–1.0) = more creative/varied",
    )

    st.divider()
    st.subheader("🧪 Edge-Case Test Runner")
    selected_topic = st.selectbox("Select Test Topic", list(TEST_TOPICS.keys()))
    run_preset = st.button(
        "Run Selected Test",
        type="primary",
        use_container_width=True,
        disabled=(selected_topic == "Custom Input (Type Below)"),
    )

    st.divider()
    if st.button("Clear Output History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 4. Session State & History Rendering
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. Helper to Stream Generation Using the Few-Shot Template
def generate_copy(raw_notes: str, chosen_tone: str, temp: float):
    # Tag user message with the active parameters for easy A/B comparison
    display_user = f"**[{chosen_tone} | Temp: {temp}]**\n\n`{raw_notes}`"
    st.session_state.messages.append({"role": "user", "content": display_user})
    with st.chat_message("user"):
        st.markdown(display_user)

    rendered_prompt = PROMPT_TEMPLATE.render(
        tone=chosen_tone,
        examples=FEW_SHOT_EXAMPLES[chosen_tone],
        notes=raw_notes,
    )

    messages = [
        {"role": "system", "content": "You are an expert copywriter."},
        {"role": "user", "content": rendered_prompt},
    ]

    formatted_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([formatted_text], return_tensors="pt").to("cuda")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=150,
        temperature=temp,
        do_sample=True,
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    with st.chat_message("assistant"):
        response = st.write_stream(streamer)

    st.session_state.messages.append({"role": "assistant", "content": response})

# 6. Trigger from Sidebar Button OR Custom Chat Input
if run_preset:
    generate_copy(TEST_TOPICS[selected_topic], tone, temperature)

if custom_notes := st.chat_input("Or paste custom product notes here..."):
    generate_copy(custom_notes, tone, temperature)