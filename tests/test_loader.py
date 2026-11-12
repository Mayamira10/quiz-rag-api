
from pathlib import Path

from app.ingestion.loader import clean_text, chapter_title


def test_clean_text_joins_hyphenated_words():
    assert clean_text("trai-\ntement") == "traitement"


def test_chapter_title():
    assert chapter_title(Path("AWS-CHAP1-INTRO.pdf")) == "AWS CHAP1 INTRO"
