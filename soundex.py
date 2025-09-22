def soundex(name: str) -> str:
    """
    Compute Soundex code for a word (phonetic matching).
    """
    name = name.upper()
    if not name:
        return ""
    first_letter = name[0]
    mappings = {
        **dict.fromkeys("BFPV", "1"),
        **dict.fromkeys("CGJKQSXZ", "2"),
        **dict.fromkeys("DT", "3"),
        **dict.fromkeys("L", "4"),
        **dict.fromkeys("MN", "5"),
        **dict.fromkeys("R", "6"),
    }
    code = first_letter
    last_digit = mappings.get(first_letter, None)

    for char in name[1:]:
        digit = mappings.get(char, None)
        if digit and digit != last_digit:
            code += digit
        last_digit = digit

    return code[:4].ljust(4, "0")
