"""Compare question-only and evidence-based answers for Microsoft FY2024.

Run: python financial_rag_demo.py
Run retrieval only: python financial_rag_demo.py --retrieve-only
Run the fixed revenue growth demo: python financial_rag_demo.py --revenue-growth
Ask your own question:
    python financial_rag_demo.py --question "How much did Microsoft's revenue grow from FY2023 to FY2024?"
Index a local copy of Microsoft's FY2024 SEC HTML filing:
    python financial_rag_demo.py --filing msft-20240630.htm --retrieve-only
"""

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FILING_URL = (
    "https://www.sec.gov/Archives/edgar/data/789019/"
    "000095017024087843/msft-20240630.htm"
)
MODEL = "qwen3.5:2b-q4_K_M"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

REVENUE = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
OPERATING_INCOME = "us-gaap:OperatingIncomeLoss"
OPERATING_CASH = "us-gaap:NetCashProvidedByUsedInOperatingActivities"
QUESTION_METRICS = {
    "revenue": REVENUE,
    "operating_income": OPERATING_INCOME,
    "operating_cash_flow": OPERATING_CASH,
}
LABELS = {
    REVENUE: "Total revenue",
    OPERATING_INCOME: "Operating income",
    OPERATING_CASH: "Net cash from operations operating cash flow",
}
QUESTIONS = [
    ("What was Microsoft's total revenue in FY2024?", REVENUE, 2024, 245122),
    ("What was Microsoft's operating income in FY2024?", OPERATING_INCOME, 2024, 109433),
    ("What was Microsoft's operating income in FY2023?", OPERATING_INCOME, 2023, 88523),
    ("What was Microsoft's net cash from operations in FY2024?", OPERATING_CASH, 2024, 118548),
]

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "amount_usd_millions": {"type": ["number", "null"]},
        "evidence_id": {"type": ["string", "null"]},
    },
    "required": ["amount_usd_millions", "evidence_id"],
    "additionalProperties": False,
}

QUESTION_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "operation": {"type": "string", "enum": ["lookup", "yoy_growth", "unsupported"]},
        "metric": {"type": ["string", "null"], "enum": [*QUESTION_METRICS, None]},
        "fiscal_years": {"type": "array", "items": {"type": "integer"}, "maxItems": 2},
    },
    "required": ["operation", "metric", "fiscal_years"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Fact:
    concept: str
    year: int
    amount: Decimal
    source_id: str

    @property
    def label(self):
        if self.concept in LABELS:
            return LABELS[self.concept]
        label = self.concept.split(":")[-1]
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label)

    def prompt_line(self, evidence_id):
        return (
            f"[{evidence_id}] Microsoft | FY{self.year} | "
            f"{self.label} | USD millions {self.amount:f}"
        )


def sample_facts():
    """A small, verified extract of the filing, with exact SEC fact IDs."""
    rows = {
        REVENUE: [
            (2024, 245122, "F_3c083f9d-9cbe-4037-b6c1-310e199227a1"),
            (2023, 211915, "F_f6620662-6db2-4b98-bd6a-3b5658226fae"),
            (2022, 198270, "F_310a5dcc-abc9-46e7-a5fa-fe3170c190c6"),
        ],
        OPERATING_INCOME: [
            (2024, 109433, "F_9f7b7768-a2fe-467b-a8b5-4ef00c08bfd6"),
            (2023, 88523, "F_a4e99565-d0ea-49e5-ae7a-fb3bd3124594"),
            (2022, 83383, "F_8a0e202f-bdcd-4e1a-933d-79dc560ce65b"),
        ],
        OPERATING_CASH: [
            (2024, 118548, "F_5e3b81df-e81c-454e-a9d2-a11ba652f66b"),
            (2023, 87582, "F_9a635dd1-2fdc-4aad-9c44-28c6703b8593"),
            (2022, 89035, "F_b8d6db70-d5d4-48f4-844e-830f6b8dcc13"),
        ],
    }
    facts = [
        Fact(concept, year, Decimal(amount), source_id)
        for concept, values in rows.items()
        for year, amount, source_id in values
    ]
    # Additional public figures link to the enclosing Item 8 section.
    distractors = {
        "Total cost of revenue": (74114, 65863, 62650),
        "Gross margin": (171008, 146052, 135620),
        "Research and development": (29510, 27195, 24512),
        "Sales and marketing": (24456, 22759, 21825),
        "General and administrative": (7609, 7575, 5900),
        "Income before income taxes": (107787, 89311, 83716),
        "Net income": (88136, 72361, 72738),
        "Net cash used in financing": (-37757, -43935, -58876),
        "Net cash used in investing": (-96970, -22680, -30311),
    }
    section = "item_8_financial_statements_and_supplem"
    facts.extend(
        Fact(f"display:{label}", year, Decimal(amount), section)
        for label, values in distractors.items()
        for year, amount in zip((2024, 2023, 2022), values)
    )
    return facts


class FilingFacts(HTMLParser):
    """Read visible, consolidated, annual USD facts from this inline XBRL filing."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.contexts = {}
        self.units = {}
        self.values = []
        self.context = None
        self.period_field = None
        self.unit = None
        self.in_measure = False
        self.fact = None
        self.hidden = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "ix:hidden":
            self.hidden = True
        if tag == "xbrli:context":
            self.context = {"id": attributes.get("id"), "segmented": False}
        if self.context is not None:
            if tag in {"xbrli:segment", "xbrli:scenario"}:
                self.context["segmented"] = True
            if tag in {"xbrli:startdate", "xbrli:enddate"}:
                self.period_field = tag
                self.context[tag] = ""
        if tag == "xbrli:unit":
            self.unit = (attributes.get("id"), [])
        if tag == "xbrli:measure" and self.unit is not None:
            self.in_measure = True
            self.unit[1].append("")
        if tag == "ix:nonfraction" and not self.hidden:
            self.fact = (attributes, [])

    def handle_data(self, data):
        if self.period_field is not None and self.context is not None:
            self.context[self.period_field] += data
        if self.in_measure and self.unit is not None:
            self.unit[1][-1] += data
        if self.fact is not None:
            self.fact[1].append(data)

    def handle_endtag(self, tag):
        if tag == "ix:hidden":
            self.hidden = False
        if tag == self.period_field:
            self.period_field = None
        if tag == "xbrli:context" and self.context is not None:
            self.contexts[self.context["id"]] = self.context
            self.context = None
        if tag == "xbrli:measure":
            self.in_measure = False
        if tag == "xbrli:unit" and self.unit is not None:
            unit_id, measures = self.unit
            self.units[unit_id] = [measure.strip().split(":")[-1] for measure in measures]
            self.unit = None
        if tag == "ix:nonfraction" and self.fact is not None:
            attributes, parts = self.fact
            self.values.append((attributes, "".join(parts)))
            self.fact = None

    def annual_facts(self):
        facts = {}
        for attributes, text in self.values:
            concept = attributes.get("name", "")
            source_id = attributes.get("id")
            context = self.contexts.get(attributes.get("contextref"), {})
            unit = self.units.get(attributes.get("unitref"))
            if not concept or not source_id or unit != ["USD"]:
                continue
            if not context or context["segmented"]:
                continue
            try:
                start = date.fromisoformat(context["xbrli:startdate"].strip())
                end = date.fromisoformat(context["xbrli:enddate"].strip())
                if not 350 <= (end - start).days <= 380:
                    continue
                amount = Decimal(re.sub(r"[,\s]", "", text))
                scale = int(attributes.get("scale") or 0)
                amount *= Decimal(10) ** (scale - 6)
                if attributes.get("sign") == "-":
                    amount = -amount
            except (KeyError, ValueError, InvalidOperation):
                continue
            if amount.is_finite():
                key = (concept, start, end, amount)
                facts.setdefault(key, Fact(concept, end.year, amount, source_id))
        return list(facts.values())


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, facts):
        self.facts = facts
        tokens = [tokenize(f"{fact.label} FY{fact.year}") for fact in facts]
        self.lengths = [len(items) for items in tokens]
        self.average_length = sum(self.lengths) / len(facts)
        self.frequencies = [Counter(items) for items in tokens]
        self.document_frequency = Counter(word for counts in self.frequencies for word in counts)

    def search(self, question, top_k=3):
        years = set(re.findall(r"\bFY\s*(\d{4})\b", question, flags=re.IGNORECASE))
        candidates = []
        query = set(tokenize(question))
        for index, fact in enumerate(self.facts):
            if years and str(fact.year) not in years:
                continue
            counts = self.frequencies[index]
            normalization = 1.2 * (0.25 + 0.75 * self.lengths[index] / self.average_length)
            score = 0.0
            for word in query & counts.keys():
                if word.startswith("fy") and word[2:].isdigit():
                    continue
                frequency = self.document_frequency[word]
                idf = math.log1p((len(self.facts) - frequency + 0.5) / (frequency + 0.5))
                score += idf * (2.2 * counts[word]) / (counts[word] + normalization)
            if score:
                candidates.append((score, fact))
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[:top_k]


def generate_json(prompt, schema, model):
    body = {
        "model": model,
        "prompt": prompt,
        "format": schema,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    answer = json.loads(result["response"], parse_float=Decimal)
    return answer, result.get("prompt_eval_count", "unavailable")


def ask_model(question, evidence, model):
    prompt = (
        "Answer the financial question in USD millions. Return the requested JSON. "
        "When evidence is supplied, use its value and cite its ID, or return null "
        "for both fields if it is insufficient. With no evidence, answer only "
        "if you know the value and set evidence_id to null.\n"
        f"Question: {question}\nEvidence:\n{evidence or '(none supplied)'}"
    )
    return generate_json(prompt, ANSWER_SCHEMA, model)


def correct_amount(answer, expected):
    amount = answer.get("amount_usd_millions")
    return type(amount) in (int, Decimal) and amount == expected


def print_fact_answer(facts, concept, years):
    label = "Revenue" if concept == REVENUE else LABELS[concept]
    selected = []
    for year in years:
        matches = [fact for fact in facts if fact.concept == concept and fact.year == year]
        if not matches:
            raise ValueError(f"Missing Microsoft {LABELS[concept].lower()} for FY{year}.")
        if len({fact.amount for fact in matches}) > 1:
            raise ValueError(f"Conflicting Microsoft {LABELS[concept].lower()} facts for FY{year}.")
        selected.append(matches[0])

    if len(selected) == 2 and selected[0].amount == 0:
        raise ValueError(f"{label} growth is undefined because FY{selected[0].year} {label.lower()} is zero.")

    for fact in selected:
        print(f"  FY{fact.year} {label.lower()}: {fact.amount:,f} USD millions")
        print(f"  Source: {FILING_URL}#{fact.source_id}")
    if len(selected) == 2:
        base, comparison = selected
        growth = (comparison.amount - base.amount) / base.amount
        print(f"{label} growth: {growth:.2%}")


def run_revenue_growth(facts):
    print("By what percentage did Microsoft's revenue grow from FY2023 to FY2024?")
    print_fact_answer(facts, REVENUE, (2023, 2024))


def run_question(question, facts, model):
    question = question.strip()
    if not question:
        raise ValueError("Enter a financial question.")
    prompt = (
        "Convert the question into a JSON plan for Microsoft's consolidated annual financials. "
        "Use metric revenue for total sales or total revenue, operating_income for operating "
        "profit, or operating_cash_flow for cash from operations. "
        "For a single value use operation lookup with one integer fiscal year. "
        "For year-over-year percentage growth use yoy_growth and put the two consecutive "
        "fiscal years in [base, comparison] order, for example [2023, 2024] for FY2024 vs FY2023. "
        "Keep explicitly requested years even outside FY2023 and FY2024. "
        "For another company, an unsupported metric or operation, or missing years, return "
        '{"operation":"unsupported","metric":null,"fiscal_years":[]}. '
        "Return only the plan.\n"
        f"Question: {question}"
    )
    plan, _ = generate_json(prompt, QUESTION_PLAN_SCHEMA, model)
    if not isinstance(plan, dict) or set(plan) != set(QUESTION_PLAN_SCHEMA["required"]):
        raise ValueError("Qwen returned an invalid question plan.")

    operation, metric, years = plan["operation"], plan["metric"], plan["fiscal_years"]
    print(f"Question: {question}")
    if operation == "unsupported":
        raise ValueError("Ask for a Microsoft annual value or year-over-year percentage growth.")
    if (
        operation not in ("lookup", "yoy_growth")
        or not isinstance(metric, str)
        or metric not in QUESTION_METRICS
        or not isinstance(years, list)
        or len(years) != (1 if operation == "lookup" else 2)
        or any(type(year) is not int for year in years)
        or (operation == "yoy_growth" and years[1] != years[0] + 1)
    ):
        raise ValueError("Qwen returned an invalid question plan.")
    print(f"Plan: {json.dumps(plan)}")
    demo_facts = [fact for fact in facts if fact.year in (2023, 2024)]
    print_fact_answer(demo_facts, QUESTION_METRICS[metric], years)


def run_benchmark(facts, model, retrieve_only):
    index = BM25(facts)
    answer_only_total = 0
    rag_total = 0
    grounded_total = 0
    retrieval_total = 0

    for question, concept, year, expected in QUESTIONS:
        ranked = index.search(question)
        evidence = {f"E{n}": fact for n, (_, fact) in enumerate(ranked, 1)}
        correct_ids = {
            key for key, fact in evidence.items()
            if fact.concept == concept and fact.year == year and fact.amount == expected
        }
        retrieval_total += bool(correct_ids)
        print(f"\nQ: {question}")
        for (score, fact), key in zip(ranked, evidence):
            print(f"  {fact.prompt_line(key)} (BM25 {score:.2f})")
            print(f"     {FILING_URL}#{fact.source_id}")
        print(f"  Retrieval hit@3: {'yes' if correct_ids else 'no'}")
        if retrieve_only:
            continue

        context = "\n".join(fact.prompt_line(key) for key, fact in evidence.items())
        baseline, baseline_tokens = ask_model(question, "", model)
        grounded, rag_tokens = ask_model(question, context, model)
        baseline_ok = correct_amount(baseline, expected)
        rag_ok = correct_amount(grounded, expected)
        citation = grounded.get("evidence_id")
        citation_ok = isinstance(citation, str) and citation in correct_ids
        answer_only_total += baseline_ok
        rag_total += rag_ok
        grounded_total += rag_ok and citation_ok

        print(f"  Expected: {expected:,} USD millions")
        print(f"  Question only: {baseline} | correct={baseline_ok} | input tokens={baseline_tokens}")
        print(f"  With evidence: {grounded} | correct={rag_ok} | citation correct={citation_ok} | input tokens={rag_tokens}")

    count = len(QUESTIONS)
    print(f"\nRetrieval hits: {retrieval_total}/{count}")
    if not retrieve_only:
        print(f"Question-only accuracy: {answer_only_total}/{count}")
        print(f"RAG accuracy: {rag_total}/{count}")
        print(f"RAG correct with matching citation: {grounded_total}/{count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filing", type=Path, help="Local SEC HTML for Microsoft FY2024")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retrieve-only", action="store_true")
    mode.add_argument("--revenue-growth", action="store_true", help="Calculate FY2023 to FY2024 revenue growth")
    mode.add_argument("--question", help="Ask a question about Microsoft's FY2023 or FY2024 financials")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    try:
        if args.filing:
            filing = FilingFacts()
            filing.feed(args.filing.read_text(encoding="utf-8-sig", errors="replace"))
            filing.close()
            facts = filing.annual_facts()
            if not any(fact.year == 2024 and fact.concept == REVENUE for fact in facts):
                raise ValueError("No FY2024 revenue fact found. Use the Microsoft FY2024 SEC HTML.")
            dataset = str(args.filing)
        else:
            facts = sample_facts()
            dataset = "verified SEC extract (36 facts: 12 metrics x 3 fiscal years)"
        print(f"Dataset: {dataset} | indexed {len(facts)} facts")
        if args.revenue_growth:
            run_revenue_growth(facts)
            return
        print(f"Model: {args.model}")
        if args.question is not None:
            run_question(args.question, facts, args.model)
        else:
            run_benchmark(facts, args.model, args.retrieve_only)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Ollama returned HTTP {error.code}: {detail}") from None
    except (URLError, TimeoutError) as error:
        raise SystemExit(f"Could not reach Ollama at {OLLAMA_URL}: {error}") from None
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
