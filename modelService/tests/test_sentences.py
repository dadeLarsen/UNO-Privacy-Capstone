from model_service.sentences import split_sentences


def texts(text: str) -> list[str]:
    return [sentence.text for sentence in split_sentences(text)]


def test_offsets_point_back_to_the_original_text():
    text = "We collect data. You can opt out!\n\nContact us?"
    sentences = split_sentences(text)
    assert [sentence.index for sentence in sentences] == [0, 1, 2]
    for sentence in sentences:
        assert text[sentence.start:sentence.end] == sentence.text
        assert sentence.text == sentence.text.strip()


def test_splits_terminators_and_keeps_closing_quotes():
    assert texts('We collect data. You can opt out! He said "Stop." Then left.') == [
        "We collect data.",
        "You can opt out!",
        'He said "Stop."',
        "Then left.",
    ]


def test_does_not_split_common_abbreviations():
    assert texts("Acme Inc. collects data. The U.S. law applies.") == [
        "Acme Inc. collects data.",
        "The U.S. law applies.",
    ]


def test_does_not_split_a_single_initial():
    assert texts("J. Smith signed it. We agree.") == ["J. Smith signed it.", "We agree."]


def test_does_not_split_decimals():
    assert texts("Version 3.5 is out. Next.") == ["Version 3.5 is out.", "Next."]


def test_a_section_number_stays_with_its_heading():
    assert texts("1. Information We Collect. We collect your email.") == [
        "1. Information We Collect.",
        "We collect your email.",
    ]
    assert texts("2.1. Cookies. We use cookies.") == ["2.1. Cookies.", "We use cookies."]


def test_a_number_that_ends_a_sentence_still_splits():
    assert texts("The limit is 30. We delete it after.") == ["The limit is 30.", "We delete it after."]


def test_blank_line_is_a_hard_boundary():
    assert texts("Heading\n\nFirst sentence. Second.") == ["Heading", "First sentence.", "Second."]


def test_a_blank_line_with_windows_line_ends_is_a_hard_boundary():
    assert texts("Heading\r\n\r\nFirst sentence. Second.") == ["Heading", "First sentence.", "Second."]


def test_a_marked_line_is_a_heading_without_its_mark_whatever_follows_it():
    text = "Intro text.\n# 2.1. Cookies. And more?\nWe use cookies. You can refuse.\r\n\r\n### Contact  \r\nWrite to us."
    sentences = split_sentences(text)
    assert [(sentence.text, sentence.heading) for sentence in sentences] == [
        ("Intro text.", False),
        ("2.1. Cookies. And more?", True),
        ("We use cookies.", False),
        ("You can refuse.", False),
        ("Contact", True),
        ("Write to us.", False),
    ]
    assert [sentence.index for sentence in sentences] == list(range(6))
    for sentence in sentences:
        assert text[sentence.start:sentence.end] == sentence.text


def test_a_number_sign_that_marks_no_heading_is_text():
    # No space after the sign, nothing after the mark, and a sign inside a line. None of them ends a span either.
    assert [(sentence.text, sentence.heading) for sentence in split_sentences("#1 in privacy.\n# \nSee # 4 below.")] == [
        ("#1 in privacy.", False),
        ("# \nSee # 4 below.", False),
    ]


def test_no_punctuation_is_one_sentence():
    assert texts("Just a heading") == ["Just a heading"]


def test_empty_and_whitespace_only_text_has_no_sentences():
    assert texts("") == []
    assert texts("   \n\n  \t") == []


def test_ellipsis_ends_a_sentence():
    assert texts("Wait... What happened?") == ["Wait...", "What happened?"]
