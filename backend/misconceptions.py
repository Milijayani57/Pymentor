"""
Misconception taxonomy and detector.

Uses Python's ast module for structural detection and falls back to
Gemini classification for runtime errors that can't be spotted statically.
"""
import ast
import re
from typing import Optional, Dict, List


MISCONCEPTIONS = {
    "off_by_one_range": {
        "name": "Off-by-one in range bounds",
        "description": "range(n) produces 0 to n-1, not 0 to n. Using range(len(x)+1) or range(1, len(x)+1) typically causes IndexError.",
        "socratic_question": "When you write range(n), what is the last number Python actually produces?",
        "common_fix": "Use range(len(x)) instead of range(len(x)+1)."
    },
    "mutable_default_arg": {
        "name": "Mutable default argument",
        "description": "Using a list or dict as a default argument creates a single shared object across all calls.",
        "socratic_question": "When is the default value of a function argument actually created - at definition time or each call?",
        "common_fix": "Use None as the default and create the list inside the function body."
    },
    "assignment_vs_equality": {
        "name": "Confusing = with ==",
        "description": "= is assignment, == tests equality. Using = where == is expected causes SyntaxError in conditions.",
        "socratic_question": "What is the difference between storing a value and checking if two values are the same?",
        "common_fix": "Use == for comparison in if/while conditions."
    },
    "missing_self": {
        "name": "Missing self parameter",
        "description": "Instance methods must take self as the first parameter. Forgetting it causes a TypeError on call.",
        "socratic_question": "When Python calls a method on an object, what extra argument does it pass in automatically?",
        "common_fix": "Add self as the first parameter of every instance method."
    },
    "indentation_error": {
        "name": "Inconsistent indentation",
        "description": "Python uses indentation to define blocks. Mixing tabs and spaces or uneven indentation breaks this.",
        "socratic_question": "How does Python know which statements belong inside an if or for block?",
        "common_fix": "Use four spaces consistently for each indentation level."
    },
    "index_out_of_range": {
        "name": "Index out of range",
        "description": "Accessing an index equal to or greater than len(sequence) raises IndexError.",
        "socratic_question": "If a list has 3 elements, what are the valid indexes?",
        "common_fix": "Check that the index is less than len(x) before accessing."
    },
    "key_error": {
        "name": "Missing dictionary key",
        "description": "Accessing a key that does not exist in a dict raises KeyError.",
        "socratic_question": "What should happen if you ask a dictionary for a key it does not contain?",
        "common_fix": "Use dict.get(key) or check 'key in dict' first."
    },
    "type_mismatch_concat": {
        "name": "String and number concatenation",
        "description": "Python does not implicitly convert numbers to strings when using +.",
        "socratic_question": "What does the + operator mean for a string, and what does it mean for a number?",
        "common_fix": "Convert the number using str(n) before concatenating, or use an f-string."
    },
    "variable_not_defined": {
        "name": "Variable used before assignment",
        "description": "Reading a name that has not been assigned raises NameError.",
        "socratic_question": "At what point does a variable start existing in Python?",
        "common_fix": "Assign a value before reading the variable."
    },
    "shadowing_builtin": {
        "name": "Shadowing a built-in name",
        "description": "Using names like list, dict, str, sum as variables hides the built-in function.",
        "socratic_question": "What happens to the built-in function list when you write list = [1, 2, 3]?",
        "common_fix": "Choose a different variable name, for example items or nums."
    },
    "infinite_loop": {
        "name": "Loop variable never updated",
        "description": "A while loop whose condition never becomes False runs forever.",
        "socratic_question": "What changes between one iteration of your while loop and the next?",
        "common_fix": "Update the loop variable inside the loop body."
    },
    "integer_division": {
        "name": "Integer division confusion",
        "description": "// is integer division, / is float division. Mixing them up gives unexpected results.",
        "socratic_question": "What is the difference between 7 / 2 and 7 // 2 in Python?",
        "common_fix": "Use / for a float result, // only when you want the integer part."
    },
    "missing_return": {
        "name": "Function missing a return",
        "description": "A function without an explicit return produces None, which often causes errors later.",
        "socratic_question": "What value does a Python function give back if you never write return inside it?",
        "common_fix": "Add a return statement with the intended value."
    },
    "comparing_strings_numbers": {
        "name": "Comparing a string to a number",
        "description": "Input from input() is always a string. Comparing it directly to a number is usually wrong.",
        "socratic_question": "What type of value does input() always return?",
        "common_fix": "Convert the input using int() or float() before comparing."
    },
    "list_vs_append": {
        "name": "Using + instead of append for lists",
        "description": "list + element fails because + expects two lists. list.append(element) adds a single item.",
        "socratic_question": "What does the + operator expect on both sides when one side is a list?",
        "common_fix": "Use list.append(x) to add one item, or list + [x] to concatenate."
    },
}


def detect_static_misconceptions(code: str) -> List[str]:
    """Detect misconceptions that can be spotted without running the code."""
    found = []
    if not code.strip():
        return found

    # Shadowing built-ins - simple check
    builtins_to_check = {"list", "dict", "str", "int", "sum", "max", "min", "len", "set", "tuple"}
    assign_pattern = re.compile(r"\b(" + "|".join(builtins_to_check) + r")\s*=(?!=)")
    if assign_pattern.search(code):
        found.append("shadowing_builtin")

    # range(len(x) + 1) - classic off-by-one
    if re.search(r"range\s*\(\s*len\s*\([^)]+\)\s*\+\s*1\s*\)", code):
        found.append("off_by_one_range")

    # AST checks
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found

    for node in ast.walk(tree):
        # Mutable default arg
        if isinstance(node, ast.FunctionDef):
            for default in node.args.defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    found.append("mutable_default_arg")
                    break

            # Missing self in method (function inside a class, no args)
            # This is a rough heuristic

        # Function with no return statement
        if isinstance(node, ast.FunctionDef):
            has_return = any(
                isinstance(sub, ast.Return) and sub.value is not None
                for sub in ast.walk(node)
            )
            # Only flag if the function name sounds like it should return something
            if not has_return and node.name.startswith(("get_", "calc", "compute", "find_", "is_", "has_")):
                found.append("missing_return")

    return list(set(found))


def detect_from_error(stderr: str) -> Optional[str]:
    """Map a runtime error message to a misconception key."""
    if not stderr:
        return None
    s = stderr.lower()
    if "indexerror" in s:
        return "index_out_of_range"
    if "keyerror" in s:
        return "key_error"
    if "nameerror" in s:
        return "variable_not_defined"
    if "indentationerror" in s or "unexpected indent" in s:
        return "indentation_error"
    if "typeerror" in s and ("str" in s and "int" in s):
        return "type_mismatch_concat"
    if "typeerror" in s and "missing" in s and "argument" in s and "self" in s:
        return "missing_self"
    if "syntaxerror" in s and "=" in s:
        return "assignment_vs_equality"
    return None


def get_misconception(key: str) -> Optional[Dict]:
    """Fetch a misconception entry by key."""
    return MISCONCEPTIONS.get(key)
