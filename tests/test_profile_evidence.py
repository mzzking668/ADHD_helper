"""用笔记原文和三份内存提议验证画像的证据边界。"""

import pytest
from pydantic import ValidationError

from app.profile import PORTRAIT_TYPES, Proposal, Statement, UserProfile
from app.profile_evidence import Quote, independent
from app.profile_memory import merge_profile
from app.task_models import TaskContext, TaskResolution


SECTION = "self_determination"
GUITAR = "我听到吉他弹得更连贯时很高兴。"
REPORT = "我把报告核对清楚后很高兴。"


def note(key, day, content):
    return {"id": key, "occurred_at": f"2026-11-{day}T20:00:00+08:00", "content": content}


def quote(key, activity="吉他", episode="练习前奏", feeling="高兴", link="direct", episode_id=None):
    return Quote(note_id=key, episode=episode, episode_id=episode_id, activity=activity,
                 feeling=feeling, link=link)


def claim(*quotes, scope="练琴", text=GUITAR):
    return Statement(dimension="competence", scope=scope, description=text,
                     mechanism="从练习反馈中感到进步", evidence=list(quotes))


def merge(current, *claims, old=None, history=(), section=SECTION, continues=None):
    drafts = {key: Proposal(inference_mode="llm", model_version="test",
                            descriptions=list(claims) if key == section else [])
              for key in PORTRAIT_TYPES}
    # 明确指定测试用的第一句任务归属。仅 continues 表示续做，忽略画像 Agent 的经历名称。
    assignments = {}
    for source in [*history, current]:
        note_id = source["id"]
        anchor = continues if continues and note_id == current["id"] else note_id
        assignments[note_id] = TaskResolution(
            note_id=note_id, task_id="task-" + anchor, episode_id="episode-" + anchor,
            relation="new" if anchor == note_id else "continue", passage_ids=[0],
        )
    context = TaskContext(current=assignments[current["id"]], assignments=assignments)
    return merge_profile(old or UserProfile(user_id="u"), drafts, current, list(history), context)


def test_two_scopes_coexist_and_only_the_repeated_one_enters_portrait():
    first = note("a", 16, "吉他前奏弹顺了，很高兴。")
    old = merge(first, claim(quote("a"))).profile
    current = note("b", 17, "吉他副歌终于连起来了，好高兴。报告核对完很高兴。")
    result = merge(current, claim(quote("b", "吉他副歌", "练习副歌")),
                   claim(quote("b", "报告", "核对报告"), scope="学习", text=REPORT),
                   old=old)
    entries = result.profile.self_determination.dimensions["competence"]
    assert {e.scope for e in entries} == {"练琴", "学习"}
    assert len({e.entry_id for e in entries}) == 2
    assert result.profile.portrait[SECTION] == [GUITAR]
    assert result.profile.candidates[SECTION] == [REPORT]

    weak = note("c", 18, "吉他合奏让我高兴。")
    update = merge(weak, claim(quote("c", "吉他合奏", "合奏"), text="我合奏时很高兴。"),
                   old=result.profile)
    assert update.skipped and update.profile == result.profile


@pytest.mark.parametrize("day,episode,excerpt", [
    (17, "练习前奏", "回想吉他前奏弹顺了，真高兴。"),
    (16, "练习副歌", "吉他副歌也弹顺了，真高兴。"),
    (17, "另一次练习", "吉他前奏弹顺了，真高兴。"),
])
def test_restatement_same_day_or_copied_text_is_not_independent(day, episode, excerpt):
    first = note("a", 16, "吉他前奏弹顺了，真高兴。")
    current = note("b", day, excerpt)
    item = claim(quote("a"), quote("b", episode=episode))
    profile = merge(current, item, history=[first], continues="a" if episode == "练习前奏" else None).profile
    assert not independent(profile.self_determination.dimensions["competence"][0].evidence)
    assert profile.candidates[SECTION] == [GUITAR]
    assert not profile.portrait[SECTION]


def test_one_resumption_across_two_days_is_only_one_episode():
    first = note("a", 16, "我在表格里写下从第十行开始。")
    current = note("b", 17, "看到昨天的标记，我从第十行接着校对。")
    item = Statement(
        dimension="interruption_recovery", scope="校对表格",
        mechanism="借助视觉标记恢复任务进度",
        description="我能借助进度标记接着校对表格。",
        evidence=[quote("a", "从第十行开始", "表格校对", feeling=""),
                  quote("b", "接着校对", "表格校对", feeling="")],
    )
    profile = merge(current, item, history=[first], section="executive_function", continues="a").profile
    assert profile.candidates["executive_function"] == [item.description]
    assert not profile.portrait["executive_function"]


def test_legacy_excerpt_and_repeated_full_sentence_count_once():
    first = note("a", 16, "吉他前奏弹顺了，很高兴。")
    old = merge(first, claim(quote("a"))).profile
    old.self_determination.dimensions["competence"][0].evidence[0].excerpt = "吉他前奏弹顺了，很高兴"
    copy = note("b", 17, first["content"])
    result = merge(copy, claim(quote("b", episode="复习前奏")), old=old)
    assert result.profile.candidates[SECTION] == [GUITAR]
    assert not result.profile.portrait[SECTION]


def test_counterexample_reusing_old_text_cannot_reinforce_it():
    first = note("a", 16, "吉他前奏弹顺了，很高兴。")
    old = merge(first, claim(quote("a"))).profile
    current = note("b", 17, "吉他副歌唱完了，我却不高兴。")
    counterexample = claim(quote("b", episode="练习副歌", feeling="不高兴"))
    counterexample.contradicts_existing = True
    result = merge(current, counterexample, old=old)
    assert result.skipped and result.profile == old
    assert not result.profile.portrait[SECTION]


def test_identical_descriptions_keep_individual_citation_decisions():
    current = note("a", 16, "吉他前奏弹顺了，很高兴。")
    result = merge(current, claim(quote("a")), claim(quote("a", "吉他副歌"), scope="另一个场景"))
    first, second = result.sources[SECTION]
    assert first["accepted"] and not second["accepted"]
    assert first["evidence"][0]["excerpt"] == current["content"]
    assert "excerpt" not in second["evidence"][0]


def test_feature_id_accumulates_contexts_and_distinct_episodes():
    first = note("a", 16, "表格顶端留下第十行。")
    first_claim = Statement(
        dimension="interruption_recovery", scope="电子表格",
        mechanism="借助可见的下一步线索回到任务",
        description="我能借助可见的进度线索找回上次停下的位置并继续。",
        evidence=[quote("a", "第十行", "实验报告整理", feeling="")],
    )
    old = merge(first, first_claim, section="executive_function").profile
    entry = old.executive_function.dimensions["interruption_recovery"][0]
    first_episode = entry.episode_ids[0]
    current = note("b", 25, "实验记录页上留着待补的两格，我照着继续填写。")
    continued = Statement(
        dimension="interruption_recovery", scope="实验记录",
        feature_id=entry.entry_id, mechanism="借助可见的下一步线索回到任务",
        description=first_claim.description,
        evidence=[quote("b", "照着继续填写", "实验报告整理", feeling="")],
    )
    one_episode = merge(current, continued, old=old, history=[first], continues="a",
                        section="executive_function").profile
    kept = one_episode.executive_function.dimensions["interruption_recovery"][0]
    assert kept.entry_id == entry.entry_id
    assert kept.contexts == ["电子表格", "实验记录"]
    assert kept.episode_ids == [first_episode]
    assert kept.evidence_note_ids == ["a", "b"]
    assert not one_episode.portrait["executive_function"]

    separate = note("c", 26, "另一份作业中，我找到白板上留的第一步并完成。")
    independent_claim = Statement(
        dimension="interruption_recovery", scope="白板上的作业",
        feature_id=entry.entry_id, mechanism="借助可见的下一步线索回到任务",
        description=first_claim.description,
        evidence=[quote("c", "找到白板上留的第一步并完成", "另一份作业", feeling="")],
    )
    established = merge(separate, independent_claim, old=one_episode, history=[current, first],
                        section="executive_function").profile
    accumulated = established.executive_function.dimensions["interruption_recovery"][0]
    assert accumulated.entry_id == entry.entry_id
    assert len(accumulated.episode_ids) == 2
    assert accumulated.evidence_note_ids == ["a", "b", "c"]
    assert established.portrait["executive_function"] == [first_claim.description]


def test_revised_feature_keeps_all_evidence_note_ids():
    first = note("a", 16, "我在报告首页写下从第四行开始。")
    original = Statement(
        dimension="startup", scope="报告起步", mechanism="把清晰的第一步放在眼前",
        description="我能把报告的第一步写在眼前再开始。",
        evidence=[quote("a", "写下从第四行开始", "实验报告第一步", feeling="")],
    )
    old = merge(first, original, section="executive_function").profile
    entry = old.executive_function.dimensions["startup"][0]

    current = note("b", 17, "我在另一份作业上写下先整理目录，再照着开始。")
    revised = Statement(
        dimension="startup", scope="作业目录起步", feature_id=entry.entry_id,
        mechanism="把清晰的第一步放在眼前",
        description="我能把任务的第一步外化，再照着提示开始。",
        evidence=[
            quote("a", "写下从第四行开始", "实验报告第一步", feeling=""),
            quote("b", "写下先整理目录，再照着开始", "整理作业目录", feeling=""),
        ],
    )
    result = merge(current, revised, old=old, history=[first], section="executive_function")
    saved = result.profile.executive_function.dimensions["startup"][0]
    assert saved.evidence_note_ids == ["a", "b"]
    assert saved.evidence_note_ids == list(dict.fromkeys(q.note_id for q in saved.evidence))
    assert saved.scope == "作业目录起步"
    assert saved.contexts == ["作业目录起步"]


def test_feature_id_cannot_cross_dimension_or_be_invented():
    first = note("a", 16, "我借助清楚的列表开始。")
    original = Statement(
        dimension="startup", scope="清单", mechanism="由可见起点启动",
        description="我能借助清楚的列表开始任务。",
        evidence=[quote("a", "清楚的列表开始", "列出作业步骤", feeling="")],
    )
    old = merge(first, original, section="executive_function").profile
    feature_id = old.executive_function.dimensions["startup"][0].entry_id
    current = note("b", 17, "在另一件事里我照着清单开始。")
    invalid = Statement(
        dimension="interruption_recovery", scope="清单",
        feature_id=feature_id, mechanism="用清单找回进度",
        description="我能借助清单找回进度。",
        evidence=[quote("b", "照着清单开始", "另一件事", feeling="")],
    )
    result = merge(current, invalid, old=old, history=[first], section="executive_function")
    assert result.skipped and result.profile == old
    fabricated = invalid.model_copy(update={"feature_id": "made-up-id"})
    result = merge(current, fabricated, old=old, history=[first], section="executive_function")
    assert result.skipped and result.profile == old


def test_two_notes_same_day_and_long_gap_continuation_share_one_episode():
    first = note("a", 16, "报告页边写着下一步从第四行开始。")
    current = note("b", 19, "隔了几天，我看见第四行的提醒后接着校对。")
    first_claim = Statement(
        dimension="interruption_recovery", scope="报告校对",
        mechanism="用外部提示找回待办位置",
        description="我能用留下的下一步提示找回任务位置并继续。",
        evidence=[quote("a", "下一步从第四行开始", "同一份报告", feeling="")],
    )
    old = merge(first, first_claim, section="executive_function").profile
    prior_id = old.executive_function.dimensions["interruption_recovery"][0].episode_ids[0]
    continued = Statement(
        dimension="interruption_recovery", scope="报告校对",
        feature_id=old.executive_function.dimensions["interruption_recovery"][0].entry_id,
        mechanism="用外部提示找回待办位置",
        description=first_claim.description,
        evidence=[quote("b", "看见第四行的提醒后接着校对", "同一份报告",
                       feeling="", episode_id=prior_id)],
    )
    result = merge(current, continued, old=old, history=[first], section="executive_function", continues="a")
    saved = result.profile.executive_function.dimensions["interruption_recovery"][0]
    assert saved.episode_ids == [prior_id]
    assert not result.profile.portrait["executive_function"]


def test_known_episode_id_can_be_reused_by_another_dimension():
    first = note("a", 16, "我在报告里写下从第四行开始，心里踏实了些。")
    startup = Statement(
        dimension="startup", scope="报告起步", mechanism="先写下清晰的第一步",
        description="我能先写下报告的第一步，再照着开始。",
        evidence=[quote("a", "写下从第四行开始", "同一份实验报告", feeling="")],
    )
    old = merge(first, startup, section="executive_function").profile
    episode_id = old.executive_function.dimensions["startup"][0].episode_ids[0]

    current = note("b", 17, "我照着昨天写下的第四行提示接着核对报告。")
    recovery = Statement(
        dimension="interruption_recovery", scope="报告续做",
        mechanism="用留下的起点提示找回进度",
        description="我能借助留下的起点提示找回报告进度并继续。",
        evidence=[quote("b", "接着核对报告", "同一份实验报告", feeling="",
                       episode_id=episode_id)],
    )
    result = merge(current, recovery, old=old, history=[first], section="executive_function", continues="a")
    saved = result.profile.executive_function.dimensions["interruption_recovery"][0]
    assert saved.episode_ids == [episode_id]
    assert result.sources["executive_function"][0]["accepted"]


def test_secondary_activity_in_same_note_has_no_primary_episode():
    current = note("a", 16, "我今天先整理报告。再练吉他。")
    item = Statement(
        dimension="startup", scope="开始两种活动",
        mechanism="借助可见的下一步开始",
        description="我能借助写下的下一步开始活动。",
        evidence=[
            quote("a", "整理报告", "核对报告", feeling=""),
            quote("a", "练吉他", "吉他练习", feeling=""),
        ],
    )
    profile = merge(current, item, section="executive_function").profile
    entry = profile.executive_function.dimensions["startup"][0]
    assert entry.episode_ids == ["episode-a"]
    assert entry.evidence[1].episode_id is None and entry.evidence[1].task_id is None
    assert profile.candidates["executive_function"] == [item.description]
    assert not profile.portrait["executive_function"]


def test_activity_and_feeling_together_must_identify_one_sentence():
    current = note("a", 16, "吉他前奏没弹顺。吉他副歌弹顺了，很高兴。")
    result = merge(current, claim(quote("a")))
    evidence = result.profile.self_determination.dimensions["competence"][0].evidence
    assert len(evidence) == 1 and evidence[0].excerpt == "吉他副歌弹顺了，很高兴。"
    assert evidence[0].occurred_at.isoformat() == current["occurred_at"]

    ambiguous = note("a", 16, "吉他前奏弹顺了，很高兴。吉他副歌弹顺了，很高兴。")
    assert merge(ambiguous, claim(quote("a"))).status == "unchanged"
    assert merge(ambiguous, claim(quote("a", "吉他副歌"))).status == "updated"


def test_a_full_sentence_can_locate_the_source_without_a_second_excerpt():
    sentence = "坐垫子上把那十几秒倒回去看了几遍，发现左脚边有块很低的小黄点，踩上去髋就能贴墙，右手刚好够到。"
    assert len(sentence) > 40
    item = quote("a", sentence, "攀岩练习", feeling="")
    assert item.locate("我请同伴帮忙录像。" + sentence, "working_memory") == sentence
    with pytest.raises(ValueError):
        item.locate(sentence.replace("左脚", "右脚"), "working_memory")


@pytest.mark.parametrize("item", [
    claim(quote("b", "报告"), scope="学习", text=REPORT),
    claim(quote("b", "很高兴。报告核对完了"), scope="学习", text=REPORT),
    claim(quote("b", "吉他前奏弹完")),
    claim(quote("b", feeling="")),
    claim(quote("b", feeling="激动")),
    claim(quote("b"), quote("a", "吉他弹顺了")),
])
def test_invalid_activity_feeling_or_citation_cannot_be_saved(item):
    earlier = note("a", 16, "吉他前奏弹完很高兴。")
    current = note("b", 17, "吉他弹顺了，很高兴。报告核对完了。")
    result = merge(current, item, history=[earlier])
    assert result.skipped and not result.agent_text[SECTION]
    assert not result.profile.self_determination.dimensions


@pytest.mark.parametrize("link", ["unclear", "adjacent", "inferred"])
def test_indirect_emotion_stays_in_note(link):
    current = note("a", 16, "吉他练完回宿舍，心里挺高兴。")
    result = merge(current, claim(quote("a", link=link)))
    assert result.skipped
    assert not result.profile.candidates[SECTION] and not result.profile.portrait[SECTION]


def test_model_cannot_supply_excerpt_timestamp_or_self_rating():
    source = quote("a")
    for extra in ({"excerpt": "自行编造的引文"}, {"occurred_at": "2026-11-17T12:00:00+08:00"}):
        with pytest.raises(ValidationError):
            Quote(**source.model_dump(), **extra)
    item = claim(source)
    for extra in ({"confidence": 0.9}, {"uncertainty": "看起来很靠谱"}):
        with pytest.raises(ValidationError):
            Statement(**item.model_dump(), **extra)


def test_entry_episode_ids_cannot_diverge_from_its_evidence():
    current = note("a", 16, "吉他前奏弹顺了，很高兴。")
    profile = merge(current, claim(quote("a"))).profile
    entry = profile.self_determination.dimensions["competence"][0]
    assert entry.episode_ids == ["episode-a"]
    with pytest.raises((AttributeError, ValueError)):
        entry.episode_ids = ["made-up"]
    assert entry.episode_ids == ["episode-a"]
    assert entry.model_dump()["episode_ids"] == ["episode-a"]
