"""Retrieve a row, extract revenue with Ollama, and calculate FY2024 growth."""

import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "qwen3.5:2b-q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
QUESTION = "What was Microsoft's total revenue growth from FY2023 to FY2024?"

# Microsoft 2024 Annual Report, Income Statements.
# https://www.microsoft.com/investor/reports/ar24/
INCOME_STATEMENT = (
    "Net income (USD millions): FY2023 72361, FY2024 88136.",
    "Total revenue (USD millions): FY2023 211915, FY2024 245122.",
    "Operating income (USD millions): FY2023 88523, FY2024 109433.",
)

REVENUE_SCHEMA = {
    "type": "object",
    "properties": {
        "fy2023": {"type": "integer"},
        "fy2024": {"type": "integer"},
        "unit": {"type": "string", "enum": ["USD millions"]},
    },
    "required": ["fy2023", "fy2024", "unit"],
    "additionalProperties": False,
}


def retrieve_row(question):
    query_words = set(re.findall(r"[a-z0-9]+", question.lower()))

    def matching_words(row):
        row_words = set(re.findall(r"[a-z0-9]+", row.lower()))
        return len(query_words & row_words)

    return max(INCOME_STATEMENT, key=matching_words)


def extract_revenue(evidence):
    request_body = {
        "model": MODEL,
        "prompt": (
            "Extract Microsoft's total revenue for FY2023 and FY2024 from "
            "the source below. Use unscaled integers in USD millions. "
            "Copy the numbers directly without calculating the growth rate.\n"
            f"Source: {evidence}"
        ),
        "format": REVENUE_SCHEMA,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    return json.loads(result["response"])


def main():
    evidence = retrieve_row(QUESTION)
    try:
        data = extract_revenue(evidence)
        if not isinstance(data, dict):
            raise ValueError("Ollama returned a value instead of an object.")
        prior = data["fy2023"]
        current = data["fy2024"]
        if type(prior) is not int or type(current) is not int or prior <= 0:
            raise ValueError("Expected integer revenues and a positive FY2023 base.")
        if data.get("unit") != "USD millions":
            raise ValueError("Expected revenue in USD millions.")
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Ollama returned HTTP {error.code}: {detail}") from None
    except (URLError, TimeoutError) as error:
        raise SystemExit(f"Could not reach the local Ollama server: {error}") from None
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Could not extract the required revenue values: {error}") from None

    print(f"Retrieved evidence: {evidence}")
    print(f"Model output: {json.dumps(data)}")
    print(f"FY2024 revenue growth: {(current - prior) / prior:.2%}")


if __name__ == "__main__":
    main()
