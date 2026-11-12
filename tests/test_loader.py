
from app.ingestion.loader import clean_text


def test_clean_text_fixes_ligatures():
    assert clean_text("ML\x1dow \x1cchiers") == "MLflow fichiers"
