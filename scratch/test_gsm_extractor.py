import re

def extract_gsm_answer(text: str) -> str | None:
    if not text:
        return None
    # 1. Match #### <number>
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    # 2. Match \boxed{<number>}
    m = re.findall(r"\\boxed\{\s*(-?[\d,]+(?:\.\d+)?)\s*\}", text)
    if m:
        return m[-1].replace(",", "").strip()
    # 3. Match 'the answer is ...' or 'The answer is ...'
    m = re.findall(r"(?:the answer is|The answer is|is|equals|=)\s*[$]?\s*(-?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return m[-1].replace(",", "").strip()
    # 4. Fallback: match any trailing number in the last line or sentence
    numbers = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if numbers:
        return numbers[-1].replace(",", "").strip()
    return None

def normalize_number(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        val = float(s)
        # If integer equivalent, return integer float
        return int(val) if val.is_integer() else val
    except ValueError:
        return None

# Test examples
test_cases = [
    ("Total: 45 + 90 + 75 = <<45+90+75=210>>210\n#### 210", 210),
    ("The answer is 42.", 42),
    ("Total is $120,000.", 120000),
    ("So there are \\boxed{15} items.", 15),
    ("- Monday: 45 books\n- Tuesday: 90 books\nTotal: 210", 210),
]
for text, expected in test_cases:
    ans = extract_gsm_answer(text)
    num = normalize_number(ans)
    print(f"Text snippet: {repr(text[-30:])} -> Extracted: {ans} (norm: {num}) == Expected: {expected} ({num == expected})")
