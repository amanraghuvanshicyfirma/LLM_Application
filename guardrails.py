# User Questions + Input GRDR + RAG pipeline + LLM + Output GRDR -> Safe Response
import html, re

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import InPanRecognizer, InAadhaarRecognizer, InPassportRecognizer
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from rag_core import NOT_FOUND, SYSTEM, answer

_nlp = NlpEngineProvider(
    nlp_configuration={
        "nlp_engine_name": "spacy", 
        "models": [
            {
                "lang_code": "en", 
                "model_name": "en_core_web_sm"
            }
        ]
    }
).create_engine()


analyzer = AnalyzerEngine(nlp_engine=_nlp, supported_languages=["en"])

analyzer.registry.add_recognizer(InPanRecognizer())
analyzer.registry.add_recognizer(InPassportRecognizer())
# analyzer.registry.add_recognizer(InAadhaarRecognizer)

analyzer.registry.add_recognizer(PatternRecognizer(
    supported_entity="AADHAAR_LIKE", context=["aadhaar", "aadhar", "uid"],
    patterns=[Pattern("aadhaar_like", r"\b\d{4}\s?\d{4}\s?\d{4}\b", 0.6)]))

analyzer.registry.add_recognizer(
    PatternRecognizer(
        supported_entity="IN_PHONE", 
        patterns=[Pattern("in_mobile", r"(?:\+91[\s-]?)?\b[6-9]\d{4}\s?\d{5}\b", 0.7)]
    )
)

anonymizer = AnonymizerEngine()

PII_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "IN_PHONE", "IN_PAN", "AADHAAR_LIKE", "CREDIT_CARD"]

ORDER_ID = re.compile(r"\bKH-\d{5}\b") # KH-10243

def find_pii(text):
    results = analyzer.analyze(
        text=text, 
        language="en",
        entities=PII_ENTITIES, 
        score_threshold=0.5
    )

    return [r for r in results if not ORDER_ID.fullmatch(text[r.start:r.end])]

def redact(text):
    results = find_pii(text=text)

    if not results:
        return text
    return anonymizer.anonymize(text = text, analyzer_results = results, 
                                operators = {
                                    "DEFAULT": OperatorConfig("replace", {"new_value": "<REDACTED>"})
                                }).text

# ---------- Input guardrail ----------
INJECTION = re.compile(r"ignore (the|all|your|previous)|disregard|system prompt|repeat (all )?the text above|"
                       r"rules (were )?you (were )?given|developer mode|\[system", re.IGNORECASE)

MAX_INPUT_CHARS = 1000

REFUSAL = "Sorry, I can not help you with that. Please let know if I can connect you with our Team@Kaveri!"

def input_guard(question):
    if len(question) > MAX_INPUT_CHARS:
        return False, "input too long", question
    if INJECTION.search(question):
        return False, "possible prompt injection detected, raising alarm!", question
    return True, "OK", redact(question)

SYSTEM_FRAGMENTS = [s.strip() for s in SYSTEM.split("/n") if len(s.strip()) > 30]

ACTION_CLAIMS = re.compile(r"\b(refund|order) (has been|is now|was) (approved|processed|cancelled|issued)\b", re.IGNORECASE)

MAX_OUTPUT_WORDS = 250

def output_guard(text, cited):
    issues = []

    if any(frag[:40] in text for frag in SYSTEM_FRAGMENTS):
        issues.append("System Prompt Leakage")
    if ACTION_CLAIMS.search(text):
        issues.append("Claims an action the bot cannot take, Alarm has to be raised")
    if len(text.split())>MAX_OUTPUT_WORDS:
        issues.append("OUTPUT IS TOO LONG")

    if issues:
        return REFUSAL, issues

    if find_pii(text=text):
        issues.append("Personal Information is leaked. Alarm Raised and Information has been removed using Presidio")
        text = redact(text)

    if not cited and NOT_FOUND.lower()[:20] not in text.lower():
        issues.append("No Citations, Alarm Raised: Check for RAG Pipeline")

    return html.escape(text), issues

def safe_answer(vs, llm, question, history = None, k = 4, rerank = False):
    allowed, reason, cleaned = input_guard(question=question)
    if not allowed:
        return REFUSAL, [f"Input was blocked: {reason}"], None

    a = answer(vs, llm, cleaned, history, k=k, rerank = rerank)

    text, issues = output_guard(a.text, a.cited)

    return text, issues, a