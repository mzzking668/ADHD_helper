import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.classification import Classification, classify_events


DEMO = SimpleNamespace(settings=SimpleNamespace(llm_enabled=False))
GUITAR = dict(interest_id="g", name="吉他学习", life_domain="兴趣", activity_type="音乐",
              latest={"event_id": "old", "description": "昨天练习吉他副歌"})


def event(event_id, activity):
    return dict(event_id=event_id, activity=activity, evidence=activity)


class Model:
    settings = SimpleNamespace(llm_enabled=True)

    def __init__(self, items):
        self.items = items
        self.calls = []

    def run(self, output_type, instructions, prompt):
        self.calls.append(json.loads(prompt))
        return None if self.items is None else output_type(items=self.items)


def existing(**changes):
    data = dict(event_id="e1", match="existing", reason="吉他副歌", **GUITAR)
    del data["latest"]
    return {**data, **changes}


def test_batch_in_catalog_order_is_restored_to_event_order():
    events = [event("e1", "又弹了那段副歌"), event("e2", "第一次去攀岩")]
    model = Model([existing(event_id="e2", match="new", interest_id=None, activity_type="体育",
                            name="攀岩", reason="初次尝试"), existing(name="吉他副歌")])
    results = classify_events(model, events, [GUITAR])
    assert len(model.calls) == 1
    assert model.calls[0]["events"] == events and model.calls[0]["catalog"] == [GUITAR]
    assert model.calls[0]["taxonomy"] == {
        "兴趣": ["音乐", "体育", "文学", "其他"],
        "工作": ["考试", "科研", "竞赛", "其他"],
    }
    assert [(r["event_id"], r["name"], r["interest_id"]) for r in results] == [
        ("e1", "吉他学习", "g"), ("e2", "攀岩", None)]


@pytest.mark.parametrize("change", [
    {"interest_id": "foreign"}, {"activity_type": "体育"}, {"life_domain": "工作", "activity_type": "考试"},
    {"match": "uncertain"}, {"match": "new"}, {"life_domain": None},
])
def test_invalid_or_ambiguous_association_never_links(change):
    row, = classify_events(Model([existing(**change)]), [event("e1", "弹吉他")], [GUITAR])
    assert row["match"] == "uncertain" and row["interest_id"] is None


@pytest.mark.parametrize("items", [None, [], [existing(event_id="invented")], [existing(), existing()]])
def test_failed_or_incomplete_model_response_is_not_demo(items):
    with pytest.raises(RuntimeError):
        classify_events(Model(items), [event("e1", "吉他")], [GUITAR])


def test_fixed_vocabulary_and_empty_input():
    with pytest.raises(ValidationError):
        Classification(**existing(activity_type="吉他专项练习区"))
    model = Model([])
    assert classify_events(model, [], [GUITAR]) == []
    assert not model.calls


def test_demo_distinguishes_activity_partition_and_ambiguous_instrument():
    rows = classify_events(DEMO, [event("a", "又想学吉他"), event("b", "吉他课作业"),
                                  event("c", "练琴"), event("d", "摄影"),
                                  event("e", "我在第一步明确时能自己动手。")], [GUITAR])
    assert [(row["life_domain"], row["activity_type"], row["match"]) for row in rows] == [
        ("兴趣", "音乐", "existing"), ("工作", "其他", "new"), (None, None, "uncertain"),
        ("兴趣", "其他", "new"), ("工作", "其他", "new")]
    assert rows[0]["interest_id"] == "g" and rows[3]["name"] == "摄影"
    duplicated = [GUITAR, {**GUITAR, "interest_id": "other"}]
    assert classify_events(DEMO, [event("a", "吉他")], duplicated)[0]["match"] == "uncertain"


def test_new_with_same_name_in_existing_partition_requires_confirmation():
    row, = classify_events(Model([existing(match="new", interest_id=None)]),
                           [event("e1", "吉他")], [GUITAR])
    assert row["match"] == "uncertain" and row["interest_id"] is None

@pytest.mark.parametrize("domain,category", [
    ("兴趣", "考试"), ("兴趣", "科研"), ("兴趣", "竞赛"),
    ("工作", "音乐"), ("工作", "体育"), ("工作", "文学"),
])
def test_wrong_branch_cannot_create_an_activity(domain, category):
    model = Model([existing(match="new", interest_id=None, life_domain=domain, activity_type=category)])
    row, = classify_events(model, [event("e1", "弹吉他")], [])
    assert row["match"] == "uncertain" and row["interest_id"] is None
    assert row["activity_type"] is None


@pytest.mark.parametrize("text,domain,category", [
    ("我弹了吉他", "兴趣", "音乐"), ("我去攀岩", "兴趣", "体育"),
    ("我在读小说", "兴趣", "文学"), ("校园摄影", "兴趣", "其他"),
    ("为了吉他考试练习", "工作", "考试"), ("科研课题", "工作", "科研"),
    ("准备软件创新大赛", "工作", "竞赛"), ("交吉他作业", "工作", "其他"),
])
def test_each_classification_path(text, domain, category):
    row, = classify_events(DEMO, [event("a", text)], [])
    assert (row["life_domain"], row["activity_type"], row["match"]) == (domain, category, "new")
