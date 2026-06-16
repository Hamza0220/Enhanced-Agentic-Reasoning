import re
import sympy as sp
from pint import UnitRegistry

ureg = UnitRegistry()


def tool_python(code: str) -> str:
    """Tool 1: Execute Python/SymPy code and return result."""
    try:
        local = {}
        exec(code, {"__builtins__": {}}, local)
        result = local.get("result", None)
        if result is None:
            result = eval(code.strip().split("\n")[-1], {"__builtins__": {}}, local)
        return str(result)
    except Exception as e:
        return f"ERROR: {e}"


def tool_unit_convert(query: str) -> str:
    """Tool 2: Convert units. Format: '5 miles to km'"""
    try:
        pattern = r"([\d.]+)\s+(\w+)\s+to\s+(\w+)"
        match = re.match(pattern, query.strip())
        if not match:
            return "ERROR: format must be '5 miles to km'"
        value, from_unit, to_unit = match.groups()
        result = (float(value) * ureg(from_unit)).to(to_unit)
        return f"{result:.4f}"
    except Exception as e:
        return f"ERROR: {e}"


def tool_verify(expression: str) -> str:
    """Tool 3: Verify a step. Format: '10 + 5 = 15'"""
    try:
        pattern = r"(.+?)=(.*)"
        match = re.match(pattern, expression.strip())
        if not match:
            return "ERROR: format must be 'expr = expected'"
        lhs, rhs = match.groups()
        computed = eval(lhs.strip(), {"__builtins__": {}})
        expected = eval(rhs.strip(), {"__builtins__": {}})
        if abs(float(computed) - float(expected)) < 1e-6:
            return f"CORRECT: {lhs.strip()} = {computed}"
        else:
            return f"WRONG: {lhs.strip()} = {computed}, not {expected}"
    except Exception as e:
        return f"ERROR: {e}"


if __name__ == "__main__":
    print("Tool 1 (Python)  :", tool_python("result = 48 / 2 + 48"))
    print("Tool 2 (Convert) :", tool_unit_convert("5 miles to kilometers"))
    print("Tool 3 (Verify)  :", tool_verify("48/2 + 48 = 72"))
    print("Tool 3 (Wrong)   :", tool_verify("10 + 5 = 16"))
