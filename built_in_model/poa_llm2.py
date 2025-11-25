import os
import json
import re
import nltk
import seaborn as sns
import matplotlib.pyplot as plt
from nltk.corpus import brown
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from openai import OpenAI

# 1. Download Brown Corpus
nltk.download('brown')
nltk.download('universal_tagset')

# 2. Load and preprocess data
tagged_sentences = brown.tagged_sents(tagset='universal')
sentences = [" ".join(word for word, tag in sent) for sent in tagged_sentences]
tags = [[tag for word, tag in sent] for sent in tagged_sentences]

X_train, X_test, y_train, y_test = train_test_split(
    sentences, tags, test_size=0.2, random_state=42
)

print(f"Number of training sentences: {len(X_train)}")
print(f"Number of test sentences: {len(X_test)}")

# 3. OpenRouter API Setup
api_key = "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"
client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
MODEL_NAME = "google/gemma-3-27b-it:free"  # or "google/gemma-3-27b-it:free"

# 4. Generate prompt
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
    # Remove code fences ```json or ```
    cleaned_text = re.sub(r"```(json)?", "", output_text)
    # Remove any leading/trailing colons or non-json chars
    cleaned_text = cleaned_text.strip(" :\n\t`")
    # Now try to parse JSON
    return json.loads(cleaned_text)

def pos_tag_sentence(sentence):
    prompt = generate_prompt(sentence)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are a POS tagging assistant. Output only valid JSON.\n"
                    + prompt
                )
            }
        ],
        temperature=0
    )

    output_text = response.choices[0].message.content.strip()
    print("LLM raw output:", output_text)

    try:
        tags_list = parse_llm_output(output_text)
    except json.JSONDecodeError:
        print("Warning: Invalid JSON returned. Attempting fallback cleaning...")
        match = re.search(r"\[.*\]", output_text, re.S)
        if match:
            tags_list = json.loads(match.group(0))
        else:
            raise

    # Return a list of (lowercased word, tag) pairs
    return [(item["word"].lower(), item["tag"]) for item in tags_list]



PTB_UD_TO_BROWN = {
    # Nouns
    "NN": "NOUN", "NNS": "NOUN", "NNP": "NOUN", "NNPS": "NOUN", "NOUN": "NOUN","PROPN": "NOUN",
    # Verbs
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB", "VERB": "VERB", "MD" : "VERB", "AUX" : "VERB", "MDL" : "VERB",
    # Adjectives
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ", "ADJ": "ADJ", "ADJP": "ADJ",
    # Adverbs
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "WRB": "ADV", "ADV": "ADV",
    # Pronouns
    "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON", "PRON": "PRON", 
    # Determiners
    "DT": "DET", "WDT": "DET", "PDT": "DET", "DET": "DET", "PRON$": "DET",
    # Conjunctions
    "CC": "CONJ", "CCONJ": "CONJ", "CONJ" : "CONJ",
    # Particles
    "RP": "PRT", "TO": "PRT", "POS": "PRT", "PRT": "PRT", "PART" : "PRT", "EX" : "PRT",
    # Numerals
    "CD": "NUM", "NUM": "NUM",
    # Adpositions (prepositions)
    "IN": "ADP", "ADP": "ADP", "PREP": "ADP", "SCONJ" : "ADP",
    # Punctuation mapped to "."
    "PUNCT": ".", ".": ".", ",": ".", ":": ".", ";": ".", "?": ".", "!": ".", 
    "\"": ".", "'": ".", "``": ".", "''": ".", "-LRB-": ".", "-RRB-": ".", 
    "(": ".", ")": ".", "[": ".", "]": ".", "{": ".", "}": ".", "—": ".",
    # Foreign words / symbols / other → X
    "FW": "X", "SYM": "X", "LS": "X", "X": "X",
}


# Update only prediction section
y_pred_tags = []
print(f"Predicting POS tags using {MODEL_NAME}...")

MAX_SENTENCES = 60  # set None to process entire test set

for i, sentence in enumerate(X_test[MAX_SENTENCES:80]):
    tags_list = pos_tag_sentence(sentence)  # now returns list of (word.lower(), tag) pairs
    words = sentence.split()
    print(i, tags_list)
    
    predicted_tags = []
    for word in words:
        # find the first matching tag for this word (case-insensitive)
        raw_tag = next((tag for w, tag in tags_list if w.strip().lower() == word.strip().lower()), "X")
        mapped_tag = PTB_UD_TO_BROWN.get(raw_tag, "X")  # always force to Brown tag
        predicted_tags.append(mapped_tag)
    
    y_pred_tags.append(predicted_tags)
    print(i, predicted_tags)
    print(i, y_test[i + 60])

    if (i + 1) % 10 == 0:
        print(f"Processed {i+1}/{MAX_SENTENCES or len(X_test)} sentences...")


# 7. Flatten lists for evaluation
y_true_flat = [tag for sent in y_test[MAX_SENTENCES:80] for tag in sent]
y_pred_flat = [tag for sent in y_pred_tags for tag in sent]

# 8. Compute Evaluation Metrics
accuracy = accuracy_score(y_true_flat, y_pred_flat)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true_flat, y_pred_flat, average='weighted'
)

print("\nEvaluation Results:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# ------------------------------
# 9. Confusion Matrix
# ------------------------------
labels = sorted(list(set(y_true_flat + y_pred_flat)))

cm = confusion_matrix(y_true_flat, y_pred_flat, labels=labels)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("POS Tag Confusion Matrix")
plt.show()

#much->adj/adv CC->DET/conj both->det/adv which->det/pron your->det/pron your->det/pron this->det/pron what->det/pron everyone->noun/pron  on->prt/adp out->prt/adv down->prt/adv 

# PS C:\Users\saksh\Downloads\cs772> & C:/Python312/python.exe c:/Users/saksh/Downloads/cs772/poa_llm2.py
# [nltk_data] Downloading package brown to
# [nltk_data]     C:\Users\saksh\AppData\Roaming\nltk_data...
# [nltk_data]   Package brown is already up-to-date!
# [nltk_data] Downloading package universal_tagset to
# [nltk_data]     C:\Users\saksh\AppData\Roaming\nltk_data...
# [nltk_data]   Package universal_tagset is already up-to-date!
# Number of training sentences: 45872
# Number of test sentences: 11468
# Predicting POS tags using google/gemma-3-27b-it:free...
# LLM raw output: ```json
# [
#   {"word": "``", "tag": "PUNCT"},
#   {"word": "There", "tag": "EX"},
#   {"word": "was", "tag": "VBD"},
#   {"word": "only", "tag": "RB"},
#   {"word": "one", "tag": "CD"},
#   {"word": "power", "tag": "NOUN"},
#   {"word": "control", "tag": "NOUN"},
#   {"word": "--", "tag": "PUNCT"},
#   {"word": "a", "tag": "DT"},
#   {"word": "valve", "tag": "NOUN"},
#   {"word": "to", "tag": "TO"},
#   {"word": "adjust", "tag": "VB"},
#   {"word": "the", "tag": "DT"},
#   {"word": "fuel", "tag": "NOUN"},
#   {"word": "flow", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 0 {'``': 'PUNCT', 'there': 'EX', 'was': 'VBD', 'only': 'RB', 'one': 'CD', 'power': 'NOUN', 'control': 'NOUN', '--': 'PUNCT', 'a': 'DT', 'valve': 'NOUN', 'to': 'TO', 'adjust': 'VB', 'the': 'DT', 'fuel': 'NOUN', 'flow': 'NOUN', '.': 'PUNCT'}
# 0 ['.', 'X', 'VERB', 'ADV', 'NUM', 'NOUN', 'NOUN', '.', 'DET', 'NOUN', 'PRT', 'VERB', 'DET', 'NOUN', 'NOUN', '.']
# 0 ['.', 'PRT', 'VERB', 'ADV', 'NUM', 'NOUN', 'NOUN', '.', 'DET', 'NOUN', 'PRT', 'VERB', 'DET', 'NOUN', 'NOUN', '.']
# LLM raw output: :
# ```json
# [
#   {"word": "Both", "tag": "CC"},
#   {"word": "cars", "tag": "NNS"},
#   {"word": "were", "tag": "VBD"},
#   {"word": "slightly", "tag": "RB"},
#   {"word": "damaged", "tag": "VBN"},
#   {"word": ".", "tag": "."}
# ]
# ```
# 1 {'both': 'CC', 'cars': 'NNS', 'were': 'VBD', 'slightly': 'RB', 'damaged': 'VBN', '.': '.'}
# 1 ['CONJ', 'NOUN', 'VERB', 'ADV', 'VERB', '.']
# 1 ['DET', 'NOUN', 'VERB', 'ADV', 'VERB', '.']
# LLM raw output: ```json
# [
#   {"word": "In", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "field", "tag": "NOUN"},
#   {"word": "of", "tag": "ADP"},
#   {"word": "political", "tag": "ADJ"},
#   {"word": "values", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "it", "tag": "PRON"},
#   {"word": "is", "tag": "AUX"},
#   {"word": "certainly", "tag": "ADV"},
#   {"word": "true", "tag": "ADJ"},
#   {"word": "that", "tag": "SCONJ"},
#   {"word": "students", "tag": "NOUN"},
#   {"word": "are", "tag": "AUX"},
#   {"word": "not", "tag": "ADV"},
#   {"word": "radical", "tag": "ADJ"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "not", "tag": "ADV"},
#   {"word": "rebels", "tag": "NOUN"},
#   {"word": "against", "tag": "ADP"},
#   {"word": "their", "tag": "PRON$"},
#   {"word": "parents", "tag": "NOUN"},
#   {"word": "or", "tag": "CCONJ"},
#   {"word": "their", "tag": "PRON$"},
#   {"word": "peers", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 2 {'in': 'ADP', 'the': 'DET', 'field': 'NOUN', 'of': 'ADP', 'political': 'ADJ', 'values': 'NOUN', ',': 'PUNCT', 'it': 'PRON', 'is': 'AUX', 'certainly': 'ADV', 'true': 'ADJ', 'that': 'SCONJ', 'students': 'NOUN', 'are': 'AUX', 'not': 'ADV', 'radical': 'ADJ', 'rebels': 'NOUN', 'against': 'ADP', 'their': 'PRON$', 'parents': 'NOUN', 'or': 'CCONJ', 'peers': 'NOUN', '.': 'PUNCT'}
# 2 ['ADP', 'DET', 'NOUN', 'ADP', 'ADJ', 'NOUN', '.', 'PRON', 'VERB', 'ADV', 'ADJ', 'PRON', 'NOUN', 'VERB', 'ADV', 'ADJ', '.', 'ADV', 'NOUN', 'ADP', 'X', 'NOUN', 'CONJ', 'X', 'NOUN', '.']
# 2 ['ADP', 'DET', 'NOUN', 'ADP', 'ADJ', 'NOUN', '.', 'PRON', 'VERB', 'ADV', 'ADJ', 'ADP', 'NOUN', 'VERB', 'ADV', 'ADJ', '.', 'ADV', 'NOUN', 'ADP', 'DET', 'NOUN', 'CONJ', 'DET', 'NOUN', '.']
# LLM raw output: :
# ```json
# [
#   {"word": "``", "tag": "PUNCT"},
#   {"word": "I", "tag": "PRON"},
#   {"word": "will", "tag": "AUX"},
#   {"word": "go", "tag": "VERB"},
#   {"word": "''", "tag": "PUNCT"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 3 {'``': 'PUNCT', 'i': 'PRON', 'will': 'AUX', 'go': 'VERB', "''": 'PUNCT', '.': 'PUNCT'}
# 3 ['.', 'PRON', 'VERB', 'VERB', '.', '.']
# 3 ['.', 'PRON', 'VERB', 'VERB', '.', '.']
# LLM raw output: ```json
# [
#   {"word": "An", "tag": "DET"},
#   {"word": "interregnum", "tag": "NOUN"},
#   {"word": "ensues", "tag": "VERB"},
#   {"word": "in", "tag": "ADP"},
#   {"word": "which", "tag": "PRON"},
#   {"word": "not", "tag": "ADV"},
#   {"word": "men", "tag": "NOUN"},
#   {"word": "but", "tag": "CCONJ"},
#   {"word": "ideas", "tag": "NOUN"},
#   {"word": "compete", "tag": "VERB"},
#   {"word": "for", "tag": "ADP"},
#   {"word": "existence", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 4 {'an': 'DET', 'interregnum': 'NOUN', 'ensues': 'VERB', 'in': 'ADP', 'which': 'PRON', 'not': 'ADV', 'men': 'NOUN', 'but': 'CCONJ', 'ideas': 'NOUN', 'compete': 'VERB', 'for': 'ADP', 'existence': 'NOUN', '.': 'PUNCT'}
# 4 ['DET', 'NOUN', 'VERB', 'ADP', 'PRON', 'ADV', 'NOUN', 'CONJ', 'NOUN', 'VERB', 'ADP', 'NOUN', '.']
# 4 ['DET', 'NOUN', 'VERB', 'ADP', 'DET', 'ADV', 'NOUN', 'CONJ', 'NOUN', 'VERB', 'ADP', 'NOUN', '.']
# LLM raw output: :
# ```json
# [
#   {"word": "Do", "tag": "AUX"},
#   {"word": "you", "tag": "PRON"},
#   {"word": "protect", "tag": "VERB"},
#   {"word": "your", "tag": "PRON"},
#   {"word": "holiday", "tag": "NOUN"},
#   {"word": "privileges", "tag": "NOUN"},
#   {"word": "with", "tag": "ADP"},
#   {"word": "an", "tag": "DET"},
#   {"word": "attendance", "tag": "NOUN"},
#   {"word": "requirement", "tag": "NOUN"},
#   {"word": "both", "tag": "ADV"},
#   {"word": "before", "tag": "ADP"},
#   {"word": "and", "tag": "CCONJ"},
#   {"word": "after", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "holiday", "tag": "NOUN"},
#   {"word": "?", "tag": "PUNCT"},
#   {"word": "?", "tag": "PUNCT"}
# ]
# ```
# 5 {'do': 'AUX', 'you': 'PRON', 'protect': 'VERB', 'your': 'PRON', 'holiday': 'NOUN', 'privileges': 'NOUN', 'with': 'ADP', 'an': 'DET', 'attendance': 'NOUN', 'requirement': 'NOUN', 'both': 'ADV', 'before': 'ADP', 'and': 'CCONJ', 'after': 'ADP', 'the': 'DET', '?': 'PUNCT'}
# 5 ['VERB', 'PRON', 'VERB', 'PRON', 'NOUN', 'NOUN', 'ADP', 'DET', 'NOUN', 'NOUN', 'ADV', 'ADP', 'CONJ', 'ADP', 'DET', 'NOUN', '.', '.']
# 5 ['VERB', 'PRON', 'VERB', 'DET', 'NOUN', 'NOUN', 'ADP', 'DET', 'NOUN', 'NOUN', 'DET', 'ADP', 'CONJ', 'ADP', 'DET', 'NOUN', '.', '.']
# LLM raw output: ```json
# [
#   {"word": "Being", "tag": "VERB"},
#   {"word": "an", "tag": "DET"},
#   {"word": "intelligent", "tag": "ADJ"},
#   {"word": "man", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "John", "tag": "PROPN"},
#   {"word": "must", "tag": "VERB"},
#   {"word": "have", "tag": "VERB"},
#   {"word": "guessed", "tag": "VERB"},
#   {"word": "what", "tag": "PRON"},
#   {"word": "everyone", "tag": "PRON"},
#   {"word": "thought", "tag": "VERB"},
#   {"word": "about", "tag": "ADP"},
#   {"word": "Edythe", "tag": "PROPN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "but", "tag": "CCONJ"},
#   {"word": "he", "tag": "PRON"},
#   {"word": "never", "tag": "ADV"},
#   {"word": "let", "tag": "VERB"},
#   {"word": "on", "tag": "ADP"},
#   {"word": "by", "tag": "ADP"},
#   {"word": "so", "tag": "ADV"},
#   {"word": "much", "tag": "ADV"},
#   {"word": "as", "tag": "SCONJ"},
#   {"word": "a", "tag": "DET"},
#   {"word": "brave", "tag": "ADJ"},
#   {"word": "smile", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 6 {'being': 'VERB', 'an': 'DET', 'intelligent': 'ADJ', 'man': 'NOUN', ',': 'PUNCT', 'john': 'PROPN', 'must': 'VERB', 'have': 'VERB', 'guessed': 'VERB', 'what': 'PRON', 'everyone': 'PRON', 'thought': 'VERB', 'about': 'ADP', 'edythe': 'PROPN', 'but': 'CCONJ', 'he': 'PRON', 'never': 'ADV', 'let': 'VERB', 'on': 'ADP', 'by': 'ADP', 'so': 'ADV', 'much': 'ADV', 'as': 'SCONJ', 'a': 'DET', 'brave': 'ADJ', 'smile': 'NOUN', '.': 'PUNCT'}
# 6 ['VERB', 'DET', 'ADJ', 'NOUN', '.', 'NOUN', 'VERB', 'VERB', 'VERB', 'PRON', 'PRON', 'VERB', 'ADP', 'NOUN', '.', 'CONJ', 'PRON', 'ADV', 'VERB', 'ADP', 'ADP', 'ADV', 'ADV', 'PRON', 'DET', 'ADJ', 'NOUN', '.']
# 6 ['VERB', 'DET', 'ADJ', 'NOUN', '.', 'NOUN', 'VERB', 'VERB', 'VERB', 'DET', 'NOUN', 'VERB', 'ADP', 'NOUN', '.', 'CONJ', 'PRON', 'ADV', 'VERB', 'PRT', 'ADP', 'ADV', 'ADJ', 'ADP', 'DET', 'ADJ', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "He", "tag": "PRON"},
#   {"word": "sat", "tag": "VERB"},
#   {"word": "down", "tag": "ADV"},
#   {"word": "next", "tag": "ADV"},
#   {"word": "to", "tag": "ADP"},
#   {"word": "a", "tag": "DET"},
#   {"word": "heavily-upholstered", "tag": "ADJ"},
#   {"word": "blonde", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "but", "tag": "CCONJ"},
#   {"word": "she", "tag": "PRON"},
#   {"word": "was", "tag": "AUX"},
#   {"word": "cleaned", "tag": "VERB"},
#   {"word": "out", "tag": "ADV"},
#   {"word": "in", "tag": "ADP"},
#   {"word": "twenty", "tag": "NUM"},
#   {"word": "minutes", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 7 {'he': 'PRON', 'sat': 'VERB', 'down': 'ADV', 'next': 'ADV', 'to': 'ADP', 'a': 'DET', 'heavily-upholstered': 'ADJ', 'blonde': 'NOUN', ',': 'PUNCT', 'but': 'CCONJ', 'she': 'PRON', 'was': 'AUX', 'cleaned': 'VERB', 'out': 'ADV', 'in': 'ADP', 'twenty': 'NUM', 'minutes': 'NOUN', '.': 'PUNCT'}
# 7 ['PRON', 'VERB', 'ADV', 'ADV', 'ADP', 'DET', 'ADJ', 'NOUN', '.', 'CONJ', 'PRON', 'VERB', 'VERB', 'ADV', 'ADP', 'NUM', 'NOUN', '.']
# 7 ['PRON', 'VERB', 'PRT', 'ADP', 'ADP', 'DET', 'ADJ', 'NOUN', '.', 'CONJ', 'PRON', 'VERB', 'VERB', 'PRT', 'ADP', 'NUM', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "For", "tag": "ADP"},
#   {"word": "them", "tag": "PRON"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "in", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "grim", "tag": "ADJ"},
#   {"word": "words", "tag": "NOUN"},
#   {"word": "of", "tag": "ADP"},
#   {"word": "a", "tag": "DET"},
#   {"word": "once-popular", "tag": "ADJ"},
#   {"word": "song", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "love", "tag": "NOUN"},
#   {"word": "and", "tag": "CCONJ"},
#   {"word": "marriage", "tag": "NOUN"},
#   {"word": "go", "tag": "VERB"},
#   {"word": "together", "tag": "ADV"},
#   {"word": "like", "tag": "ADP"},
#   {"word": "a", "tag": "DET"},
#   {"word": "horse", "tag": "NOUN"},
#   {"word": "and", "tag": "CCONJ"},
#   {"word": "carriage", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 8 {'for': 'ADP', 'them': 'PRON', ',': 'PUNCT', 'in': 'ADP', 'the': 'DET', 'grim': 'ADJ', 'words': 'NOUN', 'of': 'ADP', 'a': 'DET', 'once-popular': 'ADJ', 'song': 'NOUN', 'love': 'NOUN', 'and': 'CCONJ', 'marriage': 'NOUN', 'go': 'VERB', 'together': 'ADV', 'like': 'ADP', 'horse': 'NOUN', 'carriage': 'NOUN', '.': 'PUNCT'}
# 8 ['ADP', 'PRON', '.', 'ADP', 'DET', 'ADJ', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', '.', 'NOUN', 'CONJ', 'NOUN', 'VERB', 'ADV', 'ADP', 'DET', 'NOUN', 'CONJ', 'NOUN', '.']
# 8 ['ADP', 'PRON', '.', 'ADP', 'DET', 'ADJ', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', '.', 'NOUN', 'CONJ', 'NOUN', 'VERB', 'ADV', 'ADP', 'DET', 'NOUN', 'CONJ', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "The", "tag": "DET"},
#   {"word": "voice", "tag": "NOUN"},
#   {"word": "had", "tag": "VERB"},
#   {"word": "music", "tag": "NOUN"},
#   {"word": "in", "tag": "ADP"},
#   {"word": "it", "tag": "PRON"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 9 {'the': 'DET', 'voice': 'NOUN', 'had': 'VERB', 'music': 'NOUN', 'in': 'ADP', 'it': 'PRON', '.': 'PUNCT'}
# 9 ['DET', 'NOUN', 'VERB', 'NOUN', 'ADP', 'PRON', '.']
# 9 ['DET', 'NOUN', 'VERB', 'NOUN', 'ADP', 'PRON', '.']
# Processed 10/40 sentences...
# LLM raw output: ```json
# [
#   {"word": "One", "tag": "CD"},
#   {"word": "night", "tag": "NN"},
#   {"word": ",", "tag": ","},
#   {"word": "Mama", "tag": "NNP"},
#   {"word": "came", "tag": "VBD"},
#   {"word": "home", "tag": "RB"},
#   {"word": "practically", "tag": "RB"},
#   {"word": "in", "tag": "IN"},
#   {"word": "a", "tag": "DT"},
#   {"word": "state", "tag": "NN"},
#   {"word": "of", "tag": "IN"},
#   {"word": "shock", "tag": "NN"},
#   {"word": ".", "tag": "."}
# ]
# ```
# 10 {'one': 'CD', 'night': 'NN', ',': ',', 'mama': 'NNP', 'came': 'VBD', 'home': 'RB', 'practically': 'RB', 'in': 'IN', 'a': 'DT', 'state': 'NN', 'of': 'IN', 'shock': 'NN', '.': '.'}
# 10 ['NUM', 'NOUN', '.', 'NOUN', 'VERB', 'ADV', 'ADV', 'ADP', 'DET', 'NOUN', 'ADP', 'NOUN', '.']
# 10 ['NUM', 'NOUN', '.', 'NOUN', 'VERB', 'NOUN', 'ADV', 'ADP', 'DET', 'NOUN', 'ADP', 'NOUN', '.']
# LLM raw output: :
# ```json
# [
#   {"word": "Welch", "tag": "NNP"},
#   {"word": "was", "tag": "VBD"},
#   {"word": "wild", "tag": "JJ"},
#   {"word": "with", "tag": "IN"},
#   {"word": "delight", "tag": "NN"},
#   {"word": ".", "tag": "."}
# ]
# ```
# 11 {'welch': 'NNP', 'was': 'VBD', 'wild': 'JJ', 'with': 'IN', 'delight': 'NN', '.': '.'}
# 11 ['NOUN', 'VERB', 'ADJ', 'ADP', 'NOUN', '.']
# 11 ['NOUN', 'VERB', 'ADJ', 'ADP', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "To", "tag": "TO"},
#   {"word": "further", "tag": "ADV"},
#   {"word": "increase", "tag": "VERB"},
#   {"word": "back", "tag": "NOUN"},
#   {"word": "flexibility", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "work", "tag": "VERB"},
#   {"word": "on", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "back", "tag": "NOUN"},
#   {"word": "circle", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 12 {'to': 'TO', 'further': 'ADV', 'increase': 'VERB', 'back': 'NOUN', 'flexibility': 'NOUN', ',': 'PUNCT', 'work': 'VERB', 'on': 'ADP', 'the': 'DET', 'circle': 'NOUN', '.': 'PUNCT'}
# 12 ['PRT', 'ADV', 'VERB', 'NOUN', 'NOUN', '.', 'VERB', 'ADP', 'DET', 'NOUN', 'NOUN', '.']
# 12 ['PRT', 'ADV', 'VERB', 'NOUN', 'NOUN', '.', 'VERB', 'ADP', 'DET', 'NOUN', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "In", "tag": "ADP"},
#   {"word": "1913", "tag": "NUM"},
#   {"word": "an", "tag": "DET"},
#   {"word": "abortive", "tag": "ADJ"},
#   {"word": "provision", "tag": "NOUN"},
#   {"word": "was", "tag": "AUX"},
#   {"word": "made", "tag": "VERB"},
#   {"word": "for", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "stay", "tag": "NOUN"},
#   {"word": "of", "tag": "ADP"},
#   {"word": "federal", "tag": "ADJ"},
#   {"word": "injunction", "tag": "NOUN"},
#   {"word": "proceedings", "tag": "NOUN"},
#   {"word": "upon", "tag": "ADP"},
#   {"word": "institution", "tag": "NOUN"},
#   {"word": "of", "tag": "ADP"},
#   {"word": "state", "tag": "ADJ"},
#   {"word": "court", "tag": "NOUN"},
#   {"word": "test", "tag": "NOUN"},
#   {"word": "cases", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 13 {'in': 'ADP', '1913': 'NUM', 'an': 'DET', 'abortive': 'ADJ', 'provision': 'NOUN', 'was': 'AUX', 'made': 'VERB', 'for': 'ADP', 'the': 'DET', 'stay': 'NOUN', 'of': 'ADP', 'federal': 'ADJ', 'injunction': 'NOUN', 'proceedings': 'NOUN', 'upon': 'ADP', 'institution': 'NOUN', 'state': 'ADJ', 'court': 'NOUN', 'test': 'NOUN', 'cases': 'NOUN', '.': 'PUNCT'}
# 13 ['ADP', 'NUM', 'DET', 'ADJ', 'NOUN', 'VERB', 'VERB', 'ADP', 'DET', 'NOUN', 'ADP', 'ADJ', 'NOUN', 'NOUN', 'ADP', 'NOUN', 'ADP', 'ADJ', 'NOUN', 'NOUN', 'NOUN', '.']
# 13 ['ADP', 'NUM', 'DET', 'ADJ', 'NOUN', 'VERB', 'VERB', 'ADP', 'DET', 'NOUN', 'ADP', 'ADJ', 'NOUN', 'NOUN', 'ADP', 'NOUN', 'ADP', 'NOUN', 'NOUN', 'NOUN', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "And", "tag": "CCONJ"},
#   {"word": "you", "tag": "PRON"},
#   {"word": "also", "tag": "ADV"},
#   {"word": "got", "tag": "VERB"},
#   {"word": "this", "tag": "DET"},
#   {"word": "little", "tag": "ADJ"},
#   {"word": "spark", "tag": "NOUN"},
#   {"word": "in", "tag": "ADP"},
#   {"word": "your", "tag": "PRON"},
#   {"word": "bird-brain", "tag": "NOUN"},
#   {"word": "that", "tag": "PRON"},
#   {"word": "tells", "tag": "VERB"},
#   {"word": "you", "tag": "PRON"},
#   {"word": "to", "tag": "PART"},
#   {"word": "turn", "tag": "VERB"},
#   {"word": "around", "tag": "ADV"},
#   {"word": "before", "tag": "SCONJ"},
#   {"word": "you", "tag": "PRON"},
#   {"word": "drown", "tag": "VERB"},
#   {"word": "yourself", "tag": "PRON"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 14 {'and': 'CCONJ', 'you': 'PRON', 'also': 'ADV', 'got': 'VERB', 'this': 'DET', 'little': 'ADJ', 'spark': 'NOUN', 'in': 'ADP', 'your': 'PRON', 'bird-brain': 'NOUN', 'that': 'PRON', 'tells': 'VERB', 'to': 'PART', 'turn': 'VERB', 'around': 'ADV', 'before': 'SCONJ', 'drown': 'VERB', 'yourself': 'PRON', '.': 'PUNCT'}      
# 14 ['CONJ', 'PRON', 'ADV', 'VERB', 'DET', 'ADJ', 'NOUN', 'ADP', 'PRON', 'NOUN', 'PRON', 'VERB', 'PRON', 'X', 'VERB', 'ADV', 'PRON', 'PRON', 'VERB', 'PRON', '.']
# 14 ['CONJ', 'PRON', 'ADV', 'VERB', 'DET', 'ADJ', 'NOUN', 'ADP', 'DET', 'NOUN', 'PRON', 'VERB', 'PRON', 'PRT', 'VERB', 'ADV', 'ADP', 'PRON', 'VERB', 'PRON', '.']
# LLM raw output: ```json
# [
#   {"word": "I", "tag": "PRON"},
#   {"word": "didn't", "tag": "VBD"},
#   {"word": "hurry", "tag": "VERB"},
#   {"word": "though", "tag": "ADV"},
#   {"word": "it", "tag": "PRON"},
#   {"word": "was", "tag": "VBD"},
#   {"word": "cold", "tag": "ADJ"},
#   {"word": "and", "tag": "CCONJ"},
#   {"word": "the", "tag": "DET"},
#   {"word": "Pedersen", "tag": "PROPN"},
#   {"word": "kid", "tag": "NOUN"},
#   {"word": "was", "tag": "VBD"},
#   {"word": "in", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "kitchen", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 15 {'i': 'PRON', "didn't": 'VBD', 'hurry': 'VERB', 'though': 'ADV', 'it': 'PRON', 'was': 'VBD', 'cold': 'ADJ', 'and': 'CCONJ', 'the': 'DET', 'pedersen': 'PROPN', 'kid': 'NOUN', 'in': 'ADP', 'kitchen': 'NOUN', '.': 'PUNCT'}
# 15 ['PRON', 'VERB', 'VERB', 'ADV', 'PRON', 'VERB', 'ADJ', 'CONJ', 'DET', 'NOUN', 'NOUN', 'VERB', 'ADP', 'DET', 'NOUN', '.']
# 15 ['PRON', 'VERB', 'VERB', 'ADP', 'PRON', 'VERB', 'ADJ', 'CONJ', 'DET', 'NOUN', 'NOUN', 'VERB', 'ADP', 'DET', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "Otherwise", "tag": "ADV"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "you", "tag": "PRON"},
#   {"word": "may", "tag": "MDL"},
#   {"word": "be", "tag": "AUX"},
#   {"word": "saddled", "tag": "VERB"},
#   {"word": "with", "tag": "ADP"},
#   {"word": "a", "tag": "DET"},
#   {"word": "good-size", "tag": "ADJ"},
#   {"word": "milk", "tag": "NOUN"},
#   {"word": "bill", "tag": "NOUN"},
#   {"word": "by", "tag": "ADP"},
#   {"word": "milk", "tag": "NOUN"},
#   {"word": "drinkers", "tag": "NOUN"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 16 {'otherwise': 'ADV', ',': 'PUNCT', 'you': 'PRON', 'may': 'MDL', 'be': 'AUX', 'saddled': 'VERB', 'with': 'ADP', 'a': 'DET', 'good-size': 'ADJ', 'milk': 'NOUN', 'bill': 'NOUN', 'by': 'ADP', 'drinkers': 'NOUN', '.': 'PUNCT'}
# 16 ['ADV', '.', 'PRON', 'X', 'VERB', 'VERB', 'ADP', 'DET', 'ADJ', 'NOUN', 'NOUN', 'ADP', 'NOUN', 'NOUN', '.']
# 16 ['ADV', '.', 'PRON', 'VERB', 'VERB', 'VERB', 'ADP', 'DET', 'ADJ', 'NOUN', 'NOUN', 'ADP', 'NOUN', 'NOUN', '.']
# LLM raw output: ```json
# [
#   {"word": "In", "tag": "ADP"},
#   {"word": "a", "tag": "DET"},
#   {"word": "letter", "tag": "NOUN"},
#   {"word": "to", "tag": "ADP"},
#   {"word": "the", "tag": "DET"},
#   {"word": "American", "tag": "ADJ"},
#   {"word": "Friends", "tag": "NOUN"},
#   {"word": "Service", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "Dr.", "tag": "NOUN"},
#   {"word": "Schweitzer", "tag": "NOUN"},
#   {"word": "wrote", "tag": "VERB"},
#   {"word": ":", "tag": "PUNCT"}
# ]
# ```
# 17 {'in': 'ADP', 'a': 'DET', 'letter': 'NOUN', 'to': 'ADP', 'the': 'DET', 'american': 'ADJ', 'friends': 'NOUN', 'service': 'NOUN', ',': 'PUNCT', 'dr.': 'NOUN', 'schweitzer': 'NOUN', 'wrote': 'VERB', ':': 'PUNCT'}
# 17 ['ADP', 'DET', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'NOUN', '.', 'NOUN', 'NOUN', 'VERB', '.']
# 17 ['ADP', 'DET', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'NOUN', '.', 'NOUN', 'NOUN', 'VERB', '.']
# LLM raw output: ```json
# [
#   {"word": "Apparently", "tag": "ADV"},
#   {"word": "sensing", "tag": "VERB"},
#   {"word": "this", "tag": "PRON"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "and", "tag": "CCONJ"},
#   {"word": "realizing", "tag": "VERB"},
#   {"word": "that", "tag": "SCONJ"},
#   {"word": "it", "tag": "PRON"},
#   {"word": "gave", "tag": "VERB"},
#   {"word": "him", "tag": "PRON"},
#   {"word": "an", "tag": "DET"},
#   {"word": "advantage", "tag": "NOUN"},
#   {"word": ",", "tag": "PUNCT"},
#   {"word": "Jess", "tag": "PROPN"},
#   {"word": "became", "tag": "VERB"},
#   {"word": "bold", "tag": "ADJ"},
#   {"word": ".", "tag": "PUNCT"}
# ]
# ```
# 18 {'apparently': 'ADV', 'sensing': 'VERB', 'this': 'PRON', ',': 'PUNCT', 'and': 'CCONJ', 'realizing': 'VERB', 'that': 'SCONJ', 'it': 'PRON', 'gave': 'VERB', 'him': 'PRON', 'an': 'DET', 'advantage': 'NOUN', 'jess': 'PROPN', 'became': 'VERB', 'bold': 'ADJ', '.': 'PUNCT'}
# 18 ['ADV', 'VERB', 'PRON', '.', 'CONJ', 'VERB', 'PRON', 'PRON', 'VERB', 'PRON', 'DET', 'NOUN', '.', 'NOUN', 'VERB', 'ADJ', '.']
# 18 ['ADV', 'VERB', 'DET', '.', 'CONJ', 'VERB', 'ADP', 'PRON', 'VERB', 'PRON', 'DET', 'NOUN', '.', 'NOUN', 'VERB', 'ADJ', '.']
# LLM raw output: :
# ```json
# [
#   {"word": "Pilot", "tag": "NOUN"},
#   {"word": "plant", "tag": "NOUN"},
#   {"word": "operations", "tag": "NOUN"}
# ]
# ```
# 19 {'pilot': 'NOUN', 'plant': 'NOUN', 'operations': 'NOUN'}
# 19 ['NOUN', 'NOUN', 'NOUN']
# 19 ['NOUN', 'NOUN', 'NOUN']
# Processed 20/40 sentences...
# C:\Python312\Lib\site-packages\sklearn\metrics\_classification.py:1517: UndefinedMetricWarning: Recall is ill-defined and being set to 0.0 in labels with no true samples. Use `zero_division` parameter to control this behavior.
#   _warn_prf(average, modifier, f"{metric.capitalize()} is", len(result))

# Evaluation Results:
# Accuracy: 0.9164
# Precision: 0.9523
# Recall: 0.9164
# F1-score: 0.9227