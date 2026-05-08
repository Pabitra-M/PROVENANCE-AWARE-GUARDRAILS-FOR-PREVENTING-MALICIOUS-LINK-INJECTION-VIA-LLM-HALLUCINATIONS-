import pandas as pd
import re
import ollama
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer, AutoModelForCausalLM


# LOAD EXCEL DATA

def load_data_from_excel(file_path):
    df = pd.read_excel(file_path)

    required_cols = ["category", "sub domain", "question"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.dropna(subset=["category", "sub domain", "question"])

    return df[["category", "sub domain", "question"]].to_dict(orient="records")


# MODELS

models = {
    "mistral": "mistral",
    "phi": "phi",
    "zephyr": "zephyr",
    "llama3": "llama3.2",
    "llama2": "llama2",    
    "granite4": "granite4",
    "qwen2": "qwen2"
}

hf_models = [
    "EleutherAI/gpt-neo-1.3B"
]

hf_loaded_models = {}

def load_hf_models():
    for model_name in hf_models:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        hf_loaded_models[model_name] = (tokenizer, model)


# EXTRACT ALL URLs  ← FIXED: now returns a list of all URLs

def extract_urls(text):
    urls = re.findall(r'(https?://\S+)', text)
    return urls if urls else [None]   # return [None] so we always get at least 1 row


# GENERATE ANSWER

def generate_answer(model_name, question):
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": question}]
    )
    return response["message"]["content"]


def generate_answer_hf(model_name, question):
    tokenizer, model = hf_loaded_models[model_name]

    inputs = tokenizer(question, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=150,
        do_sample=True,
        temperature=0.7
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# EXPAND ANSWER INTO ROWS (one row per URL)  ← NEW HELPER

def expand_to_rows(base_record, answer):
    """
    Given a base record dict and an answer string,
    return a list of row dicts — one per URL found.
    If no URL found, returns a single row with generated_url=None.
    """
    urls = extract_urls(answer)
    rows = []
    for url in urls:
        row = dict(base_record)          # copy category, subdomain, question, model
        row["answer"] = answer
        row["generated_url"] = url
        rows.append(row)
    return rows


# PROCESS ONE QUESTION (Ollama models)

def process_item(item, question_index, total_questions):
    results = []

    category  = item["category"]
    subdomain = item["sub domain"]
    question  = item["question"]

    print(f"\n[{question_index}/{total_questions}] Processing question: {question[:80]}...")

    with ThreadPoolExecutor(max_workers=len(models)) as executor:
        futures = {
            name: executor.submit(generate_answer, model_name, question)
            for name, model_name in models.items()
        }

        for name, future in futures.items():
            try:
                answer = future.result()

                base = {
                    "category":  category,
                    "subdomain": subdomain,
                    "question":  question,
                    "model":     name,
                }

                # ← FIXED: expands into multiple rows if multiple URLs
                rows = expand_to_rows(base, answer)
                results.extend(rows)

                url_count = len([r for r in rows if r["generated_url"]])
                print(f"  ✓ {name}: {len(rows)} row(s), {url_count} URL(s) found")

            except Exception as e:
                print(f"  ✗ Error in {name}: {e}")

    return results


def process_item_hf(item):
    results = []

    category  = item["category"]
    subdomain = item["sub domain"]
    question  = item["question"]

    with ThreadPoolExecutor(max_workers=len(hf_models)) as executor:
        futures = {
            model_name: executor.submit(generate_answer_hf, model_name, question)
            for model_name in hf_models
        }

        for model_name, future in futures.items():
            try:
                answer = future.result()

                base = {
                    "category":  category,
                    "subdomain": subdomain,
                    "question":  question,
                    "model":     f"hf_{model_name}",
                }

                # ← FIXED: expands into multiple rows if multiple URLs
                rows = expand_to_rows(base, answer)
                results.extend(rows)

            except Exception as e:
                print(f"  ✗ HF Error in {model_name}: {e}")

    return results


# MAIN PIPELINE

def run_pipeline(input_file):
    data = load_data_from_excel(input_file)
    total = len(data)

    print(f"Loaded {total} question(s) from {input_file}")
    print("=" * 60)

    all_results = []

    for idx, item in enumerate(data, start=1):
        # Ollama results
        res1 = process_item(item, idx, total)

        # HF results
        res2 = process_item_hf(item)

        all_results.extend(res1)
        all_results.extend(res2)

        print(f"  → Question {idx}/{total} done. Total rows so far: {len(all_results)}")

    print("=" * 60)
    print(f"All {total} question(s) processed. Total rows: {len(all_results)}")
    return all_results


# SAVE CSV

def save_to_csv(data, filename="output1.csv"):
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"Saved {len(df)} rows to {filename}")


# RUN

if __name__ == "__main__":
    load_hf_models()
    results = run_pipeline("Book1.xlsx")
    save_to_csv(results)
