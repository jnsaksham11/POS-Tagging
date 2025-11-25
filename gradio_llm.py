import os
import json
import re
import nltk
import gradio as gr
from nltk.corpus import brown
from sklearn.model_selection import train_test_split
from openai import OpenAI


# --------------------------
# 3. OpenRouter API Setup
# --------------------------
api_key = ""  # Replace with your API key
client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
MODEL_NAME = "google/gemma-3-27b-it:free"

# --------------------------
# 4. Prompt and Parsing
# --------------------------
def generate_prompt(sentence):
    return f"""
Perform Part-of-Speech (POS) tagging for the following sentence.
Return results strictly as a JSON array of objects.
Each object must have 'word' and 'tag' keys.

Sentence: "{sentence}"

Example format:
[
    {{"word": "The", "tag": "DET"}},
    {{"word": "cat", "tag": "NOUN"}},
    {{"word": "sat", "tag": "VERB"}}
]
"""

def parse_llm_output(output_text):
    cleaned_text = re.sub(r"```(json)?", "", output_text)
    cleaned_text = cleaned_text.strip(" :\n\t`")
    return json.loads(cleaned_text)

def pos_tag_sentence(sentence):
    prompt = generate_prompt(sentence)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "You are a POS tagging assistant. Output only valid JSON.\n" + prompt}],
        temperature=0
    )
    output_text = response.choices[0].message.content.strip()
    try:
        tags_list = parse_llm_output(output_text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", output_text, re.S)
        if match:
            tags_list = json.loads(match.group(0))
        else:
            raise
    return [(item["word"].lower(), item["tag"]) for item in tags_list]

# --------------------------
# 5. Tag mapping: PTB/UD -> Brown
# --------------------------
PTB_UD_TO_BROWN = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "NOUN", "NNPS": "NOUN", "NOUN": "NOUN","PROPN": "NOUN",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB", "VERB": "VERB", "MD" : "VERB", "AUX" : "VERB", "MDL" : "VERB",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ", "ADJ": "ADJ", "ADJP": "ADJ",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "WRB": "ADV", "ADV": "ADV",
    "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON", "PRON": "PRON", 
    "DT": "DET", "WDT": "DET", "PDT": "DET", "DET": "DET", "PRON$": "DET",
    "CC": "CONJ", "CCONJ": "CONJ", "CONJ" : "CONJ",
    "RP": "PRT", "TO": "PRT", "POS": "PRT", "PRT": "PRT", "PART" : "PRT", "EX" : "PRT",
    "CD": "NUM", "NUM": "NUM",
    "IN": "ADP", "ADP": "ADP", "PREP": "ADP", "SCONJ" : "ADP",
    "PUNCT": ".", ".": ".", ",": ".", ":": ".", ";": ".", "?": ".", "!": ".", 
    "\"": ".", "'": ".", "``": ".", "''": ".", "-LRB-": ".", "-RRB-": ".", 
    "(": ".", ")": ".", "[": ".", "]": ".", "{": ".", "}": ".", "—": ".",
    "FW": "X", "SYM": "X", "LS": "X", "X": "X",
}

# --------------------------
# 6. Gradio Interface
# --------------------------
def gradio_pos_tagger(sentence):
    try:
        tags_list = pos_tag_sentence(sentence)
    except Exception as e:
        return str(e), "Error processing sentence."
    
    words = sentence.split()
    predicted_tags = []
    
    for word in words:
        raw_tag = next((tag for w, tag in tags_list if w.strip().lower() == word.strip().lower()), "X")
        mapped_tag = PTB_UD_TO_BROWN.get(raw_tag, "X")
        predicted_tags.append(mapped_tag)
    
    output_json = [{"word": w, "tag": t} for w, t in zip(words, predicted_tags)]
    output_text = ", ".join([f"{w}/{t}" for w, t in zip(words, predicted_tags)])
    
    return output_json, output_text

interface = gr.Interface(
    fn=gradio_pos_tagger,
    inputs=gr.Textbox(lines=2, placeholder="Enter a sentence..."),
    outputs=[gr.JSON(label="POS Tags (JSON)"), gr.Textbox(label="POS Tags (Readable)")],
    title="LLM POS Tagger",
    description="Enter a sentence and get Part-of-Speech tags predicted by the LLM."
)

interface.launch(server_port=7839)
