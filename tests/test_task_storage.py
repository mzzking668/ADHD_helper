import sqlite3

import pytest

from app.storage import Storage


def test_task_and_profile_versions_are_independent(tmp_path):
    db = Storage(tmp_path / "test.db")
    profile = {"user_id": "u", "version": 0}
    catalog = {"user_id": "u", "assignments": {"n": {"note_id": "n"}}}
    assert db.get_task_catalog("u") == (0, None)
    assert db.commit_profile("u", 0, profile, "n", task_catalog=catalog, expected_task_version=0)
    restored = Storage(db.path)
    assert restored.get_task_catalog("u") == (1, catalog)
    assert restored.get_task_catalog("other") == restored.get_task_catalog("u", demo=True) == (0, None)
    # 画像未变化也会生成新任务版本，不能让并发请求覆盖已保存的经历。
    edited = dict(profile, version=1)
    for version, data in [(0, catalog), (1, dict(catalog, user_id="other"))]:
        assert not db.commit_profile("u", 0, edited, "m", task_catalog=data, expected_task_version=version)
    assert db.get_profile("u") == profile
    assert not db.profile_processed("u", "m")
    assert db.commit_profile("u", 0, edited)
    assert db.get_task_catalog("u") == (1, catalog)
    assert not db.commit_profile("u", 0, edited, "m", task_catalog=catalog, expected_task_version=1)
    assert not db.profile_processed("u", "m")
    assert db.get_task_catalog("u") == (1, catalog)


def test_task_failure_rolls_back_both_writes_and_retry_marker(tmp_path):
    db = Storage(tmp_path / "test.db")
    with db.connect() as conn:
        conn.execute("""CREATE TRIGGER reject_task BEFORE INSERT ON task_catalogs
                        BEGIN SELECT RAISE(ABORT, 'fail'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        db.commit_profile("u", 0, {"user_id": "u", "version": 1}, "n",
                          task_catalog={"user_id": "u"}, expected_task_version=0)
    assert db.get_profile("u") is None
    assert db.get_task_catalog("u") == (0, None)
    assert not db.profile_processed("u", "n")
