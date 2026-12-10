from src.text import tokenize


def test_strips_diacritics_and_tatweel():
    assert tokenize("أَحْمَر") == tokenize("احمر")


def test_folds_letter_variants():
    assert "شفاه" in tokenize("شفاة")
    assert "مطفي" in tokenize("مطفى")


def test_peels_preposition_prefixes():
    assert "الشحن" in tokenize("بالشحن")
    assert "شحن" in tokenize("بالشحن")
    assert "القاهره" in tokenize("للقاهرة")


def test_indexes_both_article_forms():
    assert {"قاهره", "القاهره"} <= set(tokenize("القاهرة"))


def test_keeps_order_identifiers():
    tokens = tokenize("حالة طلب SMP-10577 إيه؟")
    assert "smp" in tokens and "10577" in tokens


def test_drops_stopwords():
    assert "هل" not in tokenize("هل هو في المتجر")
    assert "في" not in tokenize("هل هو في المتجر")
    assert tokenize("هل هو في") == []


def test_empty_and_punctuation_only():
    assert tokenize("") == []
    assert tokenize("؟!.") == []
