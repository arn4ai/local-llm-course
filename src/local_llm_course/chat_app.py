from threading import Thread
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

st.set_page_config(page_title="Local Qwen Chat", page_icon="🤖")
st.title("🤖 Local Qwen2.5-1.5B Chat")

# 1. Cache the model & tokenizer in GPU VRAM so they only load ONCE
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

# 2. Sidebar controls for Project 1 experimentation
with st.sidebar:
    st.header("Settings")
    tone = st.selectbox(
        "Assistant Tone",
        ["Helpful & Concise", "Luxury & Minimalist", "Energetic & Gen-Z", "Technical & B2B"],
    )
    temperature = st.slider("Temperature", min_value=0.1, max_value=1.0, value=0.7, step=0.1)
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# 3. Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 4. Handle new user input & stream tokens live
if prompt := st.chat_input("Ask something or paste product notes..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepend dynamic system prompt with the selected tone
    conversation = [
        {"role": "system", "content": f"You are a helpful AI assistant. Respond in a {tone} tone."}
    ] + st.session_state.messages

    formatted_text = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([formatted_text], return_tensors="pt").to("cuda")

    # Set up streaming so words appear as they are generated
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=256,
        temperature=temperature,
        do_sample=True,
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    with st.chat_message("assistant"):
        response = st.write_stream(streamer)

    st.session_state.messages.append({"role": "assistant", "content": response})