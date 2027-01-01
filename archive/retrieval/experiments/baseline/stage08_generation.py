import requests


def build_prompt(query, context):

    return f"""You are a financial question-answering assistant.

Answer using only the provided evidence.
Pay attention to the company, fiscal year, financial metric,
currency, and unit.
Cite your evidence using labels such as [S1].
If the evidence is insufficient, say "Insufficient evidence."

Evidence:
{context}

Question:
{query}

Answer:"""


def generate_answer(prompt, model_name):

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["response"]


def main():

    query = "What was Microsoft's total revenue in FY2025?"

    context = """[S1]
Microsoft FY2025 total revenue was 291700 USD millions.
"""

    prompt = build_prompt(query, context)

    answer = generate_answer(
        prompt,
        model_name="qwen3.5:2b-q4_K_M"
    )

    print("=== Generated Answer ===")
    print(answer)


if __name__ == "__main__":
    main()