from ragmed.retrieval.tokenize import tokenize


def test_codes_and_dosages_kept_whole():
    toks = tokenize("CYP3A4 E11.9 500mg COX-2 TESTSTUDY-001", stem=True)
    for t in ["cyp3a4", "e11.9", "500mg", "cox-2", "teststudy-001"]:
        assert t in toks


def test_negations_never_dropped():
    toks = tokenize("Do not use without a doctor, no exceptions")
    assert "not" in toks and "without" in toks and "no" in toks


def test_protected_terms_not_stemmed():
    assert "warfarin" in tokenize("Warfarin", protected=frozenset({"warfarin"}))
    assert "bleed" in tokenize("bleeding", stem=True)
    assert "bleeding" in tokenize("bleeding", stem=False)


def test_tokens_with_digits_never_stemmed():
    assert "cyp2c9s" in tokenize("CYP2C9s", stem=True)
