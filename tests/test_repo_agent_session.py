import os
from datetime import datetime, timedelta, timezone

import pytest

from analytics_env.repo_agent.session import Session, branch_name, clean

AT = datetime(2026, 12, 30, 14, 30)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("EV share shift", "agent/2026-12-30-ev-share-shift"),
        ("../../main", "agent/2026-12-30-main"),
        ("a\x1b[2Jb --force", "agent/2026-12-30-a-2jb-force"),
        ("Anteile für Köln", "agent/2026-12-30-anteile-fur-koln"),
        ("市场", "agent/2026-12-30-1430"),  # nothing left: use the time
        (None, "agent/2026-12-30-1430"),
    ],
)
def test_branch_name(title, expected):
    assert branch_name(title, AT, set()) == expected


def test_taken_names_get_a_number():
    taken = {"agent/2026-12-30-x", "agent/2026-12-30-x-2"}
    assert branch_name("x", AT, taken) == "agent/2026-12-30-x-3"


def test_taken_time_names_get_a_number():
    taken = {"agent/2026-12-30-1430"}
    assert branch_name(None, AT, taken) == "agent/2026-12-30-1430-2"


def test_long_titles_are_cut():  # slug is at most 50 characters, with no trailing hyphen
    assert (
        branch_name("word " * 40, AT, set())
        == "agent/2026-12-30-" + "word-" * 9 + "word"
    )


def test_clean_removes_terminal_and_bidi_codes():
    assert clean("a\x1b[31mb\u202ec\nd\r") == "a[31mbc\nd"


def test_session_survives_a_round_trip(tmp_path):
    session = Session(
        folder=tmp_path,
        base="ddeb0a5",
        started=datetime(
            2026, 12, 30, 14, 30, 5, 123456, tzinfo=timezone(timedelta(hours=1))
        ),
        title="Anteile für Köln 市场",
        summary="first line\nsecond line",
    )
    session.write()
    restored = Session.read(tmp_path)
    assert restored == session
    assert restored.started.utcoffset() == timedelta(hours=1)


def test_session_record_sits_outside_the_copy(tmp_path):
    session = Session(folder=tmp_path, base="ddeb0a5", started=AT)
    session.write()
    assert session.copy == tmp_path / "copy"
    assert (tmp_path / "session.json").is_file()
    assert Session.read(tmp_path) == session


def test_clean_removes_lone_surrogates():  # printing one raises UnicodeEncodeError
    assert clean("a\ud800b") == "ab"


def test_session_keeps_a_title_with_a_lone_surrogate(tmp_path):
    # The record is written before anything is cleaned.
    session = Session(folder=tmp_path, base="ddeb0a5", started=AT, title="a\ud800b")
    session.write()
    assert Session.read(tmp_path) == session


def test_an_interrupted_write_keeps_the_old_record(tmp_path, monkeypatch):
    session = Session(folder=tmp_path, base="ddeb0a5", started=AT, title="old")
    session.write()

    def fail(source, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", fail)
    session.title = "new"
    with pytest.raises(KeyboardInterrupt):
        session.write()
    assert Session.read(tmp_path).title == "old"
