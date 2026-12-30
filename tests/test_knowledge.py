from pathlib import Path

from analytics_env.knowledge import load_knowledge

GUIDE = Path(__file__).parents[1] / "knowledge" / "guide.md"


def test_the_guide_comes_first_then_notes_by_name(tmp_path):
    (tmp_path / "zebra.md").write_text("last\n", encoding="utf-8")
    (tmp_path / "ev.md").write_text("Anteil für {2024}\n", encoding="utf-8")
    (tmp_path / "guide.md").write_text("how to work\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("not a note", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.md").write_text("not a note either", encoding="utf-8")
    assert load_knowledge(tmp_path) == (
        "# guide.md\n\nhow to work\n\n"
        "# ev.md\n\nAnteil für {2024}\n\n"
        "# zebra.md\n\nlast"
    )


def test_a_missing_folder_gives_nothing(tmp_path):
    assert load_knowledge(tmp_path / "nope") == ""


def test_the_guide_is_short_and_loads():
    assert len(GUIDE.read_text(encoding="utf-8").split()) < 500
    assert load_knowledge(GUIDE.parent).startswith("# guide.md\n")
