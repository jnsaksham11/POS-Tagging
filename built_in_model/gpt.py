# # ------------------------------
# # Full LLM POS Tagging Pipeline
# # ------------------------------

# import nltk
# from nltk.corpus import brown
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
# import seaborn as sns
# import matplotlib.pyplot as plt
# import openai
# import json

# # ------------------------------
# # 1. Download Brown Corpus
# # ------------------------------
# nltk.download('brown')
# nltk.download('universal_tagset')

# # ------------------------------
# # 2. Load and Preprocess Data
# # ------------------------------
# tagged_sentences = brown.tagged_sents(tagset='universal')

# # Extract words and tags
# sentences = [[word for word, tag in sent] for sent in tagged_sentences]
# tags = [[tag for word, tag in sent] for sent in tagged_sentences]

# # Split into train/test (80/20)
# X_train, X_test, y_train, y_test = train_test_split(sentences, tags, test_size=0.2, random_state=42)

# print(f"Number of training sentences: {len(X_train)}")
# print(f"Number of test sentences: {len(X_test)}")

# # Prepare test sentences for LLM
# X_test_sentences = [" ".join(sent) for sent in X_test]
# y_test_tags = y_test

# # ------------------------------
# # 3. OpenAI API Setup
# # ------------------------------
# openai.api_key = ""  # <-- Replace with your API key

# # ------------------------------
# # 4. Functions for LLM POS tagging
# # ------------------------------
# def generate_prompt(sentence):
#     return f"""
# Perform Part-of-Speech (POS) tagging for the following sentence.
# Return the results in JSON format where each word maps to its POS tag.

# Sentence: "{sentence}"

# Example format:
# {{
#     "The": "DET",
#     "cat": "NOUN",
#     "sat": "VERB"
# }}
# """

# def pos_tag_sentence(sentence):
#     prompt = generate_prompt(sentence)
#     response = openai.chat.completions.create(
#         model="gpt-3.5-turbo",
#         messages=[
#             {"role": "system", "content": "You are a POS tagging assistant."},
#             {"role": "user", "content": prompt}
#         ],
#         temperature=0
#     )
#     output_text = response.choices[0].message.content

#     try:
#         tags_dict = json.loads(output_text.replace("'", '"'))
#     except:
#         tags_dict = {}
#     return tags_dict


# # ------------------------------
# # 5. Predict POS tags for Test Set
# # ------------------------------
# y_pred_tags = []

# print("Predicting POS tags using LLM...")
# for i, sentence in enumerate(X_test_sentences[0]):
#     tags_dict = pos_tag_sentence(sentence)
#     words = sentence.split()
#     predicted_tags = [tags_dict.get(word, "X") for word in words]  # X for unknown
#     y_pred_tags.append(predicted_tags)
    
#     if (i+1) % 50 == 0:
#         print(f"Processed {i+1}/{len(X_test_sentences)} sentences...")

# # ------------------------------
# # 6. Flatten lists for evaluation
# # ------------------------------
# y_true_flat = [tag for sent in y_test_tags for tag in sent]
# y_pred_flat = [tag for sent in y_pred_tags for tag in sent]

# # ------------------------------
# # 7. Compute Evaluation Metrics
# # ------------------------------
# accuracy = accuracy_score(y_true_flat, y_pred_flat)
# precision, recall, f1, _ = precision_recall_fscore_support(y_true_flat, y_pred_flat, average='weighted')

# print("\nEvaluation Results:")
# print(f"Accuracy: {accuracy:.4f}")
# print(f"Precision: {precision:.4f}")
# print(f"Recall: {recall:.4f}")
# print(f"F1-score: {f1:.4f}")

# # ------------------------------
# # 8. Confusion Matrix
# # ------------------------------
# labels = sorted(list(set(y_true_flat + y_pred_flat)))
# cm = confusion_matrix(y_true_flat, y_pred_flat, labels=labels)

# plt.figure(figsize=(12, 10))
# sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
# plt.xlabel("Predicted")
# plt.ylabel("True")
# plt.title("POS Tag Confusion Matrix")
# plt.show()

# # gpt-3.5-turbo
# # gpt-5-nano
# # gpt-5
# # gpt-5-mini-2025-08-07
# # gpt-5-mini
# # gpt-5-nano-2025-08-07
# # davinci-002
# # babbage-002
# # gpt-3.5-turbo-instruct
# # gpt-3.5-turbo-instruct-0914
# # dall-e-3
# # dall-e-2
# # gpt-3.5-turbo-1106
# # tts-1-hd
# # tts-1-1106
# # tts-1-hd-1106
# # text-embedding-3-small
# # text-embedding-3-large
# # gpt-3.5-turbo-0125
# # gpt-4o
# # gpt-4o-2024-05-13
# # gpt-4o-mini-2024-07-18
# # gpt-4o-mini
# # gpt-4o-2024-08-06
# # o1-mini-2024-09-12
# # o1-mini
# # gpt-4o-audio-preview-2024-10-01
# # gpt-4o-audio-preview
# # omni-moderation-latest
# # omni-moderation-2024-09-26
# # gpt-4o-audio-preview-2024-12-17
# # gpt-4o-mini-audio-preview-2024-12-17
# # o1-2024-12-17
# # o1
# # gpt-4o-mini-audio-preview
# # o3-mini
# # o3-mini-2025-01-31
# # gpt-4o-2024-11-20
# # gpt-4o-search-preview-2025-03-11
# # gpt-4o-search-preview
# # gpt-4o-mini-search-preview-2025-03-11
# # gpt-4o-mini-search-preview
# # gpt-4o-transcribe
# # gpt-4o-mini-transcribe
# # gpt-4o-mini-tts
# # o3-2025-04-16
# # o4-mini-2025-04-16
# # o3
# # o4-mini
# # gpt-4.1-2025-04-14
# # gpt-4.1
# # gpt-4.1-mini-2025-04-14
# # gpt-4.1-mini
# # gpt-4.1-nano-2025-04-14
# # gpt-4.1-nano
# # gpt-image-1
# # gpt-4o-audio-preview-2025-06-03
# # gpt-5-chat-latest
# # gpt-5-2025-08-07
# # whisper-1
# # tts-1
# # gpt-3.5-turbo-16k
# # text-embedding-ada-002

# ------------------------------
# Full LLM POS Tagging Pipeline with OpenRouter Gemma
# ------------------------------

import nltk
from nltk.corpus import brown
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from openai import OpenAI
import json
import os
import re

# ------------------------------
# 1. Download Brown Corpus
# ------------------------------
nltk.download('brown')
nltk.download('universal_tagset')

# ------------------------------
# 2. Load and preprocess data
# ------------------------------
tagged_sentences = brown.tagged_sents(tagset='universal')

# Extract words and tags
sentences = [" ".join(word for word, tag in sent) for sent in tagged_sentences]
tags = [[tag for word, tag in sent] for sent in tagged_sentences]

# Split into train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(sentences, tags, test_size=0.2, random_state=42)

print(f"Number of training sentences: {len(X_train)}")
print(f"Number of test sentences: {len(X_test)}")

# ------------------------------
# 3. OpenRouter API Setup
# ------------------------------
api_key = ""
client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

# ------------------------------
# 4. Function to generate prompt
# ------------------------------
def generate_prompt(sentence):
    return f"""
Perform Part-of-Speech (POS) tagging for the following sentence.
Return the results in JSON format where each word maps to its POS tag.

Sentence: "{sentence}"

Example format:
{{
    "The": "DET",
    "cat": "NOUN",
    "sat": "VERB"
}}
"""

# ------------------------------
# 5. POS tagging function
def pos_tag_sentence(sentence):
    prompt = generate_prompt(sentence)
    response = client.chat.completions.create(
        model="google/gemma-3-12b-it:free",  
        messages=[
            {"role": "system", "content": "You are a POS tagging assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    output_text = response.choices[0].message.content.strip()
    print("LLM raw output:", output_text)  # Debug

    # --- Step 1: remove code fences ---
    cleaned_text = re.sub(r"```(json)?", "", output_text).strip()
    cleaned_text = cleaned_text.strip("` \n")

    # --- Step 2: try to parse JSON ---
    try:
        tags_dict = json.loads(cleaned_text)
    except:
        # Fallback parser for line-by-line output
        tags_dict = {}
        for line in cleaned_text.splitlines():
            if ":" in line:
                word, tag = line.split(":", 1)
                tags_dict[word.strip().strip('"')] = tag.strip().strip('",')
    return tags_dict

print(pos_tag_sentence(X_test[1]))
print(y_test[1])

# ------------------------------
# 6. Predict POS tags for Test Set
# ------------------------------
y_pred_tags = []

print("Predicting POS tags using Gemma 3 27B...")
for i, sentence in enumerate(X_test[:10]):
    tags_dict = pos_tag_sentence(sentence)
    words = sentence.split()
    print(tags_dict)
    print()
    predicted_tags = [tags_dict.get(word, "X") for word in words]  # X for unknown
    y_pred_tags.append(predicted_tags)
    
    if (i+1) % 50 == 0:
        print(f"Processed {i+1}/{len(X_test)} sentences...")

# ------------------------------
# 7. Flatten lists for evaluation
# ------------------------------
y_true_flat = [tag for sent in y_test[:10] for tag in sent]
y_pred_flat = [tag for sent in y_pred_tags for tag in sent]

# ------------------------------
# 8. Compute Evaluation Metrics
# ------------------------------
accuracy = accuracy_score(y_true_flat, y_pred_flat)
precision, recall, f1, _ = precision_recall_fscore_support(y_true_flat, y_pred_flat, average='weighted')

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
