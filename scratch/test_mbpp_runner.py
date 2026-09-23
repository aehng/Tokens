import ast, re, subprocess, sys

def extract_python_code(text: str) -> str:
    """Extract python code from markdown codeblocks or raw text."""
    # Try triple backtick block first
    m = re.search(r"```(?:python)?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # If no backticks, search for def ...
    m = re.search(r"(def\s+.*)", text, re.DOTALL)
    if m:
        return m.group(1)
    return text

def run_mbpp_tests(code_str: str, assert_statements: list[str], timeout_s: float = 5.0) -> dict:
    code = extract_python_code(code_str)
    # Check syntax
    try:
        ast.parse(code)
        syntax_valid = True
        syntax_err = None
    except SyntaxError as e:
        return {
            "syntax_valid": False,
            "syntax_error": str(e),
            "tests_available": len(assert_statements),
            "tests_passed": 0,
            "problem_pass": False,
            "runtime_error": None,
            "timeout": False,
            "clean_code": code,
        }

    # Execute with asserts
    test_script = code + "\n\n" + "\n".join(assert_statements)
    try:
        res = subprocess.run(
            [sys.executable, "-c", test_script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if res.returncode == 0:
            return {
                "syntax_valid": True,
                "syntax_error": None,
                "tests_available": len(assert_statements),
                "tests_passed": len(assert_statements),
                "problem_pass": True,
                "runtime_error": None,
                "timeout": False,
                "clean_code": code,
            }
        else:
            return {
                "syntax_valid": True,
                "syntax_error": None,
                "tests_available": len(assert_statements),
                "tests_passed": 0,
                "problem_pass": False,
                "runtime_error": res.stderr.strip()[:300],
                "timeout": False,
                "clean_code": code,
            }
    except subprocess.TimeoutExpired:
        return {
            "syntax_valid": True,
            "syntax_error": None,
            "tests_available": len(assert_statements),
            "tests_passed": 0,
            "problem_pass": False,
            "runtime_error": "Timeout",
            "timeout": True,
            "clean_code": code,
        }

# Test on ground truth of sample 0
import json
with open("data/cached_pure_pred_val_60.json") as f:
    d = json.load(f)[0]

tests = [line.strip() for line in d["ground_truth_response"].splitlines() if line.strip().startswith("assert")]
gt_code = d["ground_truth_response"].split("# Tests")[0]
res = run_mbpp_tests(gt_code, tests)
print("Result on GT code:", res)
