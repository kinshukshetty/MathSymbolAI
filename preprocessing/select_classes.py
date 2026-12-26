"""Select exactly 75 mathematical symbol classes from HASYv1.

Selection is metadata-driven, NOT "take the first 75 classes":
  * Ordinary Latin letters, digits and unrelated characters are excluded.
  * Greek letters, operators, relations, arrows, delimiters, logic/set symbols,
    calculus notation, math functions, blackboard/calligraphic notation and
    mathematical Unicode characters are recognised as mathematical symbols.
  * The 75 most frequently represented eligible classes are kept.
  * Their sample counts, a permanent label->index mapping and a highlighted
    distribution chart are saved for training and for website predictions.

Run after analyse_dataset.py:
    python preprocessing/select_classes.py
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd

from analyse_dataset import GRAPHS_DIR, load_symbol_table, plot_class_distribution

PROCESSED_DIR = Path(__file__).resolve().parents[1] / "dataset" / "processed"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
TARGET_CLASS_COUNT = 75

# ---------------------------------------------------------------------------
# Explicit mathematical-symbol vocabulary
# ---------------------------------------------------------------------------

GREEK_NAMES = {
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "varkappa", "lambda", "mu", "nu",
    "xi", "omicron", "pi", "varpi", "rho", "varrho", "sigma", "varsigma",
    "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega",
}
GREEK_UPPER = {
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta",
    "Iota", "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho",
    "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega",
}
GREEK_COMMANDS = {name.lower() for name in (GREEK_NAMES | GREEK_UPPER)}

MATH_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "coth", "log", "ln", "lg", "exp", "lim", "limsup",
    "liminf", "max", "min", "sup", "inf", "arg", "deg", "det", "dim", "mod",
    "gcd", "lcm", "ker", "hom", "Pr", "argmax", "argmin",
}

OPERATOR_COMMANDS = {
    "sum", "prod", "coprod", "int", "iint", "iiint", "oint", "sqrt",
    "partial", "nabla", "infty", "pm", "mp", "times", "div", "cdot",
    "cdotp", "cdots", "ldots", "vdots", "ddots", "dots", "circ", "ast",
    "star", "bullet", "oplus", "ominus", "otimes", "oslash", "odot",
    "bigoplus", "bigotimes", "bigcup", "bigcap", "bigvee", "bigwedge",
    "cap", "cup", "uplus", "sqcap", "sqcup", "setminus", "smallsetminus",
    "wedge", "vee", "land", "lor", "angle", "measuredangle", "triangle",
    "square", "blacksquare", "diamond", "dagger", "ddagger", "amalg",
    "circledast", "circledcirc", "barwedge", "doublebarwedge", "veebar",
    "curlyvee", "curlywedge", "intercal", "top", "bot", "perp", "parallel",
    "nparallel", "mid", "nmid", "degree", "prime", "backprime", "flat",
    "natural", "sharp", "hbar", "ell", "aleph", "wp", "Re", "Im",
}
OPERATOR_COMMANDS = {name.strip().lower() for name in OPERATOR_COMMANDS}

RELATION_COMMANDS = {
    "le", "leq", "leqq", "leqslant", "ge", "geq", "geqq", "geqslant",
    "ne", "neq", "nequiv", "approx", "approxeq", "equiv", "sim", "simeq",
    "cong", "asymp", "doteq", "propto", "ll", "gg", "lll", "ggg",
    "prec", "succ", "preceq", "succeq", "subset", "supset", "subseteq",
    "supseteq", "subsetneq", "supsetneq", "sqsubset", "sqsupset",
    "sqsubseteq", "sqsupseteq", "in", "ni", "notin", "notni", "owns",
    "vdash", "dashv", "models", "vDash", "nvdash", "nvDash", "triangleq",
    "leftrightharpoons", "rightleftharpoons", "smile", "frown",
    "lessgtr", "gtrless", "lesssim", "gtrsim", "llless", "gggtr",
    "between", "pitchfork", "smallfrown", "smallsmile", "vartriangleleft",
    "vartriangleright", "triangleleft", "triangleright", "not",
}
RELATION_COMMANDS = {name.strip().lower() for name in RELATION_COMMANDS}

LOGIC_AND_ARROW_COMMANDS = {
    "forall", "exists", "nexists", "neg", "lnot", "implies", "iff",
    "to", "gets", "mapsto", "longmapsto", "leftarrow", "rightarrow",
    "leftarrowtail", "rightarrowtail", "leftrightarrow", "Leftarrow",
    "Rightarrow", "Leftrightarrow", "Longleftarrow", "Longrightarrow",
    "Longleftrightarrow", "uparrow", "downarrow", "updownarrow", "Uparrow",
    "Downarrow", "Updownarrow", "nearrow", "searrow", "swarrow", "nwarrow",
    "hookleftarrow", "hookrightarrow", "twoheadleftarrow", "twoheadrightarrow",
    "rightharpoonup", "rightharpoondown", "leftharpoonup", "leftharpoondown",
    "rightleftharpoons", "looparrowleft", "looparrowright", "curvearrowleft",
    "curvearrowright", "multimap", "leadsto", "dashrightarrow",
    "dashleftarrow", "risingdotseq", "fallingdotseq", "emptyset",
    "varnothing", "complement", "therefore", "because",
}
LOGIC_AND_ARROW_COMMANDS = {name.strip().lower() for name in LOGIC_AND_ARROW_COMMANDS}

DELIMITER_COMMANDS = {
    "langle", "rangle", "lceil", "rceil", "lfloor", "rfloor", "lbrace",
    "rbrace", "lbrack", "rbrack", "lvert", "rvert", "lVert", "rVert",
    "vert", "Vert", "backslash", "llbracket", "rrbracket", "llgroup",
    "rrgroup", "ulcorner", "urcorner", "llcorner", "lrcorner",
}
DELIMITER_COMMANDS = {name.strip().lower() for name in DELIMITER_COMMANDS}

# Mathematical alphabets (blackboard bold, calligraphic, script, fraktur).
MATH_ALPHABET_COMMANDS = {"mathds", "mathbb", "mathcal", "mathscr", "mathfrak", "mathbf"}

MATH_COMMAND_VOCAB = (
    GREEK_COMMANDS
    | MATH_FUNCTIONS
    | OPERATOR_COMMANDS
    | RELATION_COMMANDS
    | LOGIC_AND_ARROW_COMMANDS
    | DELIMITER_COMMANDS
    | MATH_ALPHABET_COMMANDS
)

# Unambiguously non-mathematical characters / decorative symbols in HASYv1.
UNRELATED_COMMANDS = {
    "&", "#", "%", "$", "copyright", "checkmark", "heartsuit", "lightning",
    "male", "female", "aa", "s", "smiley", "frowny", "clubsuit", "spadesuit",
    "diamondsuit", "yen", "pounds", "euro", "sun", "moon", "starofdavid",
}

# Plain ASCII characters that are genuinely used in handwritten mathematics.
ASCII_MATH_CHARS = set("+-=<>()[]{}/|.,:!'")

EXTRA_UNICODE_MATH = {"°", "′", "″", "‵", "□", "△", "▽", "○", "●", "∮", "∯", "∰"}

MATH_WORD_NAMES = GREEK_NAMES | MATH_FUNCTIONS | {
    "plus", "minus", "equal", "equals", "notequal", "times", "divide",
    "sum", "summation", "product", "integral", "sqrt", "root", "infinity",
    "partial", "nabla", "forall", "exists", "subset", "supset", "cup", "cap",
    "emptyset", "angle", "perp", "parallel", "leq", "geq", "approx", "equiv",
    "sim", "propto", "rightarrow", "leftarrow", "mapsto", "pm", "mp",
    "prime", "degree", "log", "ln", "exp", "lim", "sin", "cos", "tan",
}


def clean_latex(text: str) -> str:
    """Remove math-mode delimiters and empty trailing braces from LaTeX."""
    cleaned = str(text).strip().strip("$").strip()
    while cleaned.startswith("{") and cleaned.endswith("}"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _command_and_argument(latex_clean: str) -> tuple[str, str]:
    """Split '\\mathds{R}' into ('mathds', 'R'); '\\sqrt{}' into ('sqrt', '').

    The command keeps its original case so '\\Sigma' is not confused with
    '\\sigma' when choosing a display glyph or a human-readable name.
    """
    if not latex_clean.startswith("\\"):
        return "", ""
    body = latex_clean[1:]
    if "{" in body:
        command, rest = body.split("{", 1)
        argument = rest.split("}", 1)[0]
    else:
        command, argument = body, ""
    return command.strip(), argument.strip()


def classify_symbol(latex: str, name: str) -> tuple[bool, str]:
    """Return (is_eligible, category) for one HASY symbol entry."""
    latex_clean = clean_latex(latex)
    name_clean = str(name).strip()
    command, argument = _command_and_argument(latex_clean)
    command_lower = command.lower()
    name_lower = name_clean.lower()

    if name_lower.startswith("unknown") or not (latex_clean or name_clean):
        return False, "unknown"

    # Exclude unrelated / decorative characters explicitly.
    if command_lower in UNRELATED_COMMANDS or name_lower in UNRELATED_COMMANDS:
        return False, "unrelated_character"
    if len(latex_clean) == 1 and latex_clean.isascii() and not latex_clean.isalnum():
        if latex_clean not in ASCII_MATH_CHARS:
            return False, "unrelated_character"
    if len(name_clean) == 1 and name_clean.isascii() and not name_clean.isalnum():
        if name_clean not in ASCII_MATH_CHARS:
            return False, "unrelated_character"

    # Exclude ordinary Latin letters and digits.
    if len(name_clean) == 1 and name_clean.isascii() and name_clean.isalnum():
        return False, "letter_or_digit"
    if len(latex_clean) == 1 and latex_clean.isascii() and latex_clean.isalnum():
        return False, "letter_or_digit"
    if name_clean.isascii() and name_clean.isalpha():
        if name_lower not in MATH_WORD_NAMES and command_lower not in MATH_COMMAND_VOCAB:
            return False, "alphabetic_word"

    # --- Positive mathematical-symbol criteria ---
    if command_lower in MATH_ALPHABET_COMMANDS and argument and (
        len(argument) == 1 and (argument.isalpha() or argument.isdigit())
    ):
        return True, "math_alphabet"
    if command_lower in GREEK_COMMANDS or name_lower in GREEK_NAMES:
        return True, "greek"
    if command_lower in MATH_FUNCTIONS or name_lower in MATH_FUNCTIONS:
        return True, "math_function"
    if command_lower in OPERATOR_COMMANDS or name_lower in OPERATOR_COMMANDS:
        return True, "operator"
    if command_lower in RELATION_COMMANDS or name_lower in RELATION_COMMANDS:
        return True, "relation"
    if command_lower in LOGIC_AND_ARROW_COMMANDS or name_lower in LOGIC_AND_ARROW_COMMANDS:
        return True, "logic_or_arrow"
    if command_lower in DELIMITER_COMMANDS:
        return True, "delimiter"

    for candidate in (latex_clean, name_clean):
        if len(candidate) == 1:
            if unicodedata.category(candidate) == "Sm" or candidate in ASCII_MATH_CHARS or candidate in EXTRA_UNICODE_MATH:
                return True, "math_character"

    return False, "other"


LATEX_TO_UNICODE = {
    "sum": "∑", "prod": "∏", "int": "∫", "iint": "∬", "oint": "∮",
    "sqrt": "√", "infty": "∞", "partial": "∂", "nabla": "∇",
    "pm": "±", "mp": "∓", "times": "×", "div": "÷", "cdot": "⋅",
    "circ": "∘", "ast": "∗", "bullet": "∙", "star": "⋆",
    "le": "≤", "leq": "≤", "leqslant": "≤", "ge": "≥", "geq": "≥",
    "geqslant": "≥", "ne": "≠", "neq": "≠", "approx": "≈", "equiv": "≡",
    "sim": "∼", "simeq": "≃", "cong": "≅", "propto": "∝",
    "ll": "≪", "gg": "≫", "lesssim": "≲", "gtrsim": "≳",
    "prec": "≺", "succ": "≻", "subset": "⊂", "supset": "⊃",
    "subseteq": "⊆", "supseteq": "⊇", "in": "∈", "notin": "∉",
    "ni": "∋", "cup": "∪", "cap": "∩", "setminus": "∖",
    "emptyset": "∅", "varnothing": "∅", "forall": "∀", "exists": "∃",
    "nexists": "∄", "neg": "¬", "wedge": "∧", "vee": "∨",
    "oplus": "⊕", "ominus": "⊖", "otimes": "⊗", "odot": "⊙",
    "perp": "⊥", "bot": "⊥", "top": "⊤", "parallel": "∥",
    "mid": "∣", "nmid": "∤", "vdash": "⊢", "vDash": "⊨",
    "models": "⊨", "angle": "∠", "degree": "°", "triangle": "△",
    "square": "□", "blacksquare": "■", "prime": "′", "hbar": "ℏ",
    "ell": "ℓ", "aleph": "ℵ", "wp": "℘", "therefore": "∴", "because": "∵",
    "rightarrow": "→", "leftarrow": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔",
    "mapsto": "↦", "hookrightarrow": "↪", "twoheadrightarrow": "↠",
    "uparrow": "↑", "downarrow": "↓", "updownarrow": "↕",
    "leadsto": "⇝", "to": "→", "gets": "←", "implies": "⇒", "iff": "⇔",
    "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋",
    "lceil": "⌈", "rceil": "⌉", "llbracket": "⟦", "rrbracket": "⟧",
    "ldots": "…", "dots": "…", "vdots": "⋮", "ddots": "⋱",
    "varkappa": "ϰ", "varnothing": "∅", "triangleq": "≜",
}
GREEK_GLYPHS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "varkappa": "ϰ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "omicron": "ο", "pi": "π", "varpi": "ϖ",
    "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "ϕ",
    "chi": "χ", "psi": "ψ", "omega": "ω",
}
GREEK_UPPER_GLYPHS = {
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ",
    "Omega": "Ω", "Alpha": "Α", "Beta": "Β", "Epsilon": "Ε",
    "Zeta": "Ζ", "Eta": "Η", "Iota": "Ι", "Kappa": "Κ", "Mu": "Μ",
    "Nu": "Ν", "Omicron": "Ο", "Rho": "Ρ", "Tau": "Τ", "Chi": "Χ",
}
BLACKBOARD_GLYPHS = {
    "R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ",
    "P": "ℙ", "E": "𝔼", "1": "𝟙",
}
CALLIGRAPHIC_GLYPHS = {"O": "𝒪", "L": "ℒ", "F": "ℱ", "P": "𝒫", "A": "𝒜", "C": "𝒞"}

FRIENDLY_NAMES = {
    "Rightarrow": "Implies (right double arrow)",
    "Leftrightarrow": "If and only if (double arrow)",
    "rightarrow": "Right arrow",
    "leftarrow": "Left arrow",
    "mapsto": "Maps to",
    "sim": "Similar to",
    "cong": "Congruent to",
    "simeq": "Approximately equal / similar to",
    "circ": "Circle operator / composition",
    "llbracket": "Left double square bracket",
    "bot": "Bottom / perpendicular",
    "sum": "Summation", "int": "Integral", "oint": "Contour integral",
    "prod": "Product", "sqrt": "Square root", "infty": "Infinity",
    "partial": "Partial derivative", "nabla": "Nabla / gradient",
    "forall": "For all", "exists": "There exists", "neg": "Logical negation",
    "wedge": "Logical and / wedge", "vee": "Logical or / vee",
    "emptyset": "Empty set", "varnothing": "Empty set",
    "subseteq": "Subset or equal", "supseteq": "Superset or equal",
    "notin": "Not an element of", "Rightarrow": "Implies",
    "Leftrightarrow": "If and only if", "mapsto": "Maps to",
    "equiv": "Equivalent to", "neq": "Not equal to",
    "approx": "Approximately equal", "propto": "Proportional to",
    "leq": "Less than or equal to", "geq": "Greater than or equal to",
    "lesssim": "Less than or approximately", "gtrsim": "Greater than or approximately",
    "in": "Element of", "pm": "Plus or minus", "times": "Multiplication",
    "cdot": "Dot product / multiplication", "cup": "Set union",
    "cap": "Set intersection", "oplus": "Direct sum / XOR",
    "otimes": "Tensor product", "perp": "Perpendicular",
    "vdash": "Provable / entails", "models": "Models / satisfies",
    "therefore": "Therefore", "mathds": "Blackboard-bold notation",
    "mathbb": "Blackboard-bold notation", "mathcal": "Calligraphic notation",
    "mathscr": "Script notation", "ell": "Script l (ell)",
    "hbar": "Planck constant over 2π", "aleph": "Aleph (cardinality)",
    "square": "Square operator", "blacksquare": "Filled square",
    "propto": "Proportional to", "partial": "Partial derivative",
}


def display_symbol(latex: str, name: str) -> str:
    """Choose a human-friendly printed glyph for a class."""
    latex_clean = clean_latex(latex)
    if len(latex_clean) == 1:
        return latex_clean
    command, argument = _command_and_argument(latex_clean)
    if command.lower() in MATH_ALPHABET_COMMANDS and argument:
        if command.lower() in {"mathds", "mathbb"}:
            return BLACKBOARD_GLYPHS.get(argument, argument)
        return CALLIGRAPHIC_GLYPHS.get(argument, argument)
    # Case-sensitive lookup first preserves upper-case Greek and double arrows.
    if command in LATEX_TO_UNICODE:
        return LATEX_TO_UNICODE[command]
    if command[:1].isupper() and command in GREEK_UPPER_GLYPHS:
        return GREEK_UPPER_GLYPHS[command]
    if command.lower() in GREEK_GLYPHS:
        return GREEK_GLYPHS[command.lower()]
    if command.lower() in LATEX_TO_UNICODE:
        return LATEX_TO_UNICODE[command.lower()]
    if len(name) == 1:
        return name
    return latex_clean or name


def human_name(latex: str, name: str) -> str:
    """Produce a readable symbol description for the results card."""
    latex_clean = clean_latex(latex)
    command, argument = _command_and_argument(latex_clean)
    if command in FRIENDLY_NAMES:
        base = FRIENDLY_NAMES[command]
        if command.lower() in MATH_ALPHABET_COMMANDS and argument:
            return f"{base} {argument}"
        return base
    if command.lower() in FRIENDLY_NAMES:
        base = FRIENDLY_NAMES[command.lower()]
        if command.lower() in MATH_ALPHABET_COMMANDS and argument:
            return f"{base} {argument}"
        return base
    if command[:1].isupper() and command in GREEK_UPPER_GLYPHS:
        return f"Greek capital letter {command}"
    if command.lower() in GREEK_GLYPHS:
        return f"Greek letter {command.lower()}"
    if len(latex_clean) == 1:
        return "Mathematical bracket" if latex_clean in "()[]{}" else "Mathematical symbol"
    if name and not name.startswith("unknown"):
        base = name.replace("_", " ").strip()
        if base.lower() in MATH_FUNCTIONS:
            return f"{base.lower()} (mathematical function)"
        return base.capitalize()
    return command.capitalize() if command else "Mathematical symbol"


def main() -> None:
    table = load_symbol_table()
    classifications = [
        classify_symbol(str(row.latex), str(row.name))
        for row in table.itertuples(index=False)
    ]
    table["eligible"] = [item[0] for item in classifications]
    table["category"] = [item[1] for item in classifications]
    table["display_symbol"] = [
        display_symbol(str(row.latex), str(row.name)) if row.eligible else ""
        for row in table.itertuples(index=False)
    ]

    eligible = table[(table["eligible"]) & (table["actual_count"] > 0)].copy()
    excluded_reasons = table[~table["eligible"]]["category"].value_counts().to_dict()

    print(f"Metadata classes analysed : {len(table)}")
    print(f"Eligible math classes     : {len(eligible)}")
    print(f"Exclusion breakdown       : {excluded_reasons}")

    if len(eligible) < TARGET_CLASS_COUNT:
        raise SystemExit(
            f"ERROR: Only {len(eligible)} eligible mathematical symbol classes were found, "
            f"but {TARGET_CLASS_COUNT} are required. No unrelated symbols were substituted."
        )

    preferred = (
        eligible.sort_values(["actual_count", "symbol_id"], ascending=[False, True])
        .head(TARGET_CLASS_COUNT)
        .reset_index(drop=True)
    )
    preferred.insert(0, "index", range(TARGET_CLASS_COUNT))
    selected_csv = PROCESSED_DIR / "selected_classes.csv"
    preferred[[
        "index", "symbol_id", "display_symbol", "latex", "name",
        "category", "actual_count",
    ]].rename(columns={"actual_count": "sample_count"}).to_csv(selected_csv, index=False)

    mapping = {
        "num_classes": TARGET_CLASS_COUNT,
        "dataset": "HASYv1",
        "notes": "Index-based labels used identically during training and prediction.",
        "classes": [],
        "symbol_id_to_index": {},
    }
    for row in preferred.itertuples(index=False):
        mapping["classes"].append({
            "index": int(row.index),
            "symbol_id": int(row.symbol_id),
            "symbol": row.display_symbol,
            "latex": clean_latex(str(row.latex)),
            "name": human_name(str(row.latex), str(row.name)),
            "category": row.category,
            "sample_count": int(row.actual_count),
        })
        mapping["symbol_id_to_index"][str(int(row.symbol_id))] = int(row.index)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mapping_path = MODELS_DIR / "class_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as handle:
        json.dump(mapping, handle, indent=2, ensure_ascii=False)

    chart_path = GRAPHS_DIR / "class_distribution_selected.png"
    plot_class_distribution(table, chart_path, highlight_ids=set(preferred["symbol_id"].tolist()))

    print(f"\nSelected {TARGET_CLASS_COUNT} eligible mathematical symbol classes:")
    for row in preferred.head(15).itertuples(index=False):
        print(f"  [{int(row.index):2d}] id={int(row.symbol_id):3d} "
              f"{row.display_symbol:<4} {str(row.latex):<16} "
              f"{row.name:<16} n={int(row.actual_count)}")
    print("  ... (full list in dataset/processed/selected_classes.csv)")
    print(f"Saved {selected_csv}")
    print(f"Saved {mapping_path}")
    print(f"Saved {chart_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
