"""离线演示只摘录明确的第一人称自述，不按爱好或完成次数推测人格。"""
import re

from pydantic import ValidationError

from .profile import Statement

RULES = {
    "big_five": {
        "openness": r"我(?:一直|通常)?喜欢(?:尝试|探索|接触)(?:不同|陌生|新)",
        "conscientiousness": r"我习惯(?:提前|先计划|先列出)",
        "extraversion": r"我(?:通常|一直)喜欢和人交流",
        "agreeableness": r"我和人合作时习惯",
        "neuroticism": r"我在压力下通常",
    },
    "executive_function": {
        "startup": r"我(?:在|只要|能|通常|面对).*(?:动手|起步|开工|开始任务|迈出第一步)",
        "switching": r"我(?:在|能|通常).*(?:切换任务|切换到)",
        "time_management": r"我(?:在|能|通常).*(?:估计用时|安排时间)",
        "working_memory": r"我(?:在|能|通常).*(?:记住步骤|记住目标)",
        "interruption_recovery": r"我(?:在|能|通常|被).*(?:接着做|接着完成|接着练|找回进度)",
    },
    "self_determination": {
        "autonomy": r"我(?:更)?(?:喜欢|希望|偏好)(?:自己|自主)(?:定|选择|安排|决定)",
        "competence": r"我(?:在|看到|能看见|每当).*(?:成就感|觉得自己在进步)",
        "relatedness": r"我(?:更)?(?:喜欢|希望|偏好)(?:和|有人|独自|熟悉的|朋友|同伴)",
    },
}


def demo_descriptions(section: str, note: dict) -> list:
    descriptions = []
    for dimension, pattern in RULES[section].items():
        for clause in re.split(r"[。！？；;\n]", note["content"]):
            text = clause.strip()
            if not re.match(pattern, text) or any(w in text for w in ("这周", "最近", "刚才", "今晚")):
                continue
            # 演示只摘录本人陈述，不猜测两段文字是否在讲不同经历。
            feeling = ""
            if dimension in ("competence", "neuroticism"):
                emotion = re.search(r"成就感|觉得自己在进步|紧张|焦虑|害怕|不安|担心", text)
                if not emotion:
                    continue
                feeling = emotion.group()
            try:
                statement = Statement(
                    dimension=dimension, scope=text.split("，")[0][:32], description=text + "。",
                    mechanism="用户直接表达的偏好或能力",
                    evidence=[dict(note_id=note["id"], activity=text[:20],
                                   feeling=feeling, link="direct")],
                )
            except ValidationError:
                continue
            descriptions.append(statement.model_dump())
            break
    return descriptions
