"""Offline Russian instructions, resolved against actual project tracks."""

import re

ROLES = {
    "bass": r"бас(?:а|у|ом|е|ы|ов\w*|ух\w*)?|саб\w*|bass",
    "drums": r"ударн\w*|барабан[ыаовм]*|драм[ыс]?|drums",
    "lead": r"мелоди\w*|лид(?:а|у|ом|е)?|солирующ\w*|lead",
    "arp": r"арпеджи\w*|арп\w*",
    "pad": r"п[эе]д\w*|атмосфер\w*|pad",
    "chords": r"аккорд\w*",
    "inner": r"внутренн\w* голос\w*",
    "counter": r"контрмелоди\w*",
}
DRUMS = {
    "kick": r"бочк\w*|кик\w*|kick",
    "snare": r"малый барабан|снейр\w*|рабочий|snare",
    "hats": r"х[эеа]т\w*|тарелк\w*|hats",
    "percussion": r"перкусси\w*",
}
RECALL = r"как обычно|как всегда|в моем стиле|по моему вкусу|как в прошлый раз|как я люблю"
PROTECT = r"не (?:трогай|меняй|изменяй|затрагивай)|оставь .*(?:как есть|без изменений)|кроме"
DEGREE = r"слегка|чуть|немного|едва|капельку"
STRONG = r"сильно|заметно|радикально|максимально|гораздо"


def key(track):
    name = track.name.lower()
    return name if name in DRUMS else track.role


def resolve(song, index, start, end, text, rules, preferences):
    tracks = dict(enumerate(song.tracks[1:], 1))
    if index not in tracks:
        raise ValueError("Выберите партию.")

    def active(i):
        return any(start <= n.start and n.end <= end for n in tracks[i].notes)

    def targets(s):
        ids = {int(n) for n in re.findall(r"(?:дорожк\w*|парти[яиюе]|трек\w*|№|#)\s*№?\s*(\d+)", s)}
        if ids:
            if not ids <= tracks.keys():
                raise ValueError("Такой дорожки нет.")
            return ids
        if re.search(
            r"\b(?:все партии|все дорожки|весь микс|всем партиям|все инструменты|всю аранжировку)\b",
            s,
        ):
            return {i for i in tracks if active(i)}
        if re.search(r"добав\w* контр|созда\w* контр|придумай контр|напиши контр", s):
            s = re.sub(r"контрмелоди\w*", "", s)
        for role, pattern in {**DRUMS, **ROLES}.items():
            if not re.search(r"\b(?:" + pattern + r")\b", s):
                continue
            found = [i for i, t in tracks.items() if key(t) == role or t.role == role]
            if not found:
                raise ValueError("Партия не найдена. Укажите номер дорожки.")
            if role == "drums":
                ids.update(i for i in found if active(i))
                if not ids:
                    raise ValueError("В выделении нет ударных.")
            elif len(found) > 1:
                raise ValueError("Уточните партию номером дорожки, например «дорожку 2 тише».")
            else:
                ids.update(found)
            if role == "snare":
                s = s.replace("малый барабан", "")
        return ids

    text = " ".join(text.lower().replace("ё", "е").replace("\n", ";").split())
    text = re.sub(r"убавь громкость", "тише", text)
    text = re.sub(r"менее (?:агрессив|резк|жестк)\w*", "мягче", text)
    text = re.sub(r"менее плотн\w*", "реже", text)
    text = re.sub(r"менее громк\w*", "тише", text)
    text = re.sub(r"\bкроме\b", ", кроме", text)
    groups = []
    pending = set()
    excluded = set()
    current = {index}
    for clause in re.split(r"[,;.!?]+|\s+(?:а|но|зато|при этом|и|плюс)\s+", text):
        clause = clause.strip()
        if not clause:
            continue
        if re.search(r"реверб|эффект|фильтр|тональн|темп\b|панорам|транспон|октав", clause):
            raise ValueError("Эта правка пока не поддерживается.")
        ids = targets(re.sub(r"(?:под |в такт (?:с )?|вместе с )бочк\w*", "", clause))
        if re.search(PROTECT, clause):
            if not ids:
                raise ValueError("Укажите, какую партию оставить без изменений.")
            excluded.update(ids | pending)
            pending.clear()
            continue
        if re.search(r"\b(?:не|без)\b", clause):
            raise ValueError("Уточните пожелание. Можно написать «бас тише, ударные не трогай».")
        actions = {k for k, (pattern, _) in rules.items() if re.search(pattern, clause)}
        if (
            "counter" in actions
            and re.search(r"контрмелоди", clause)
            and len(actions) > 1
            and not re.search("добав|созда|придум|напиши", clause)
        ):
            actions.remove("counter")
        recall = bool(re.search(RECALL, clause))
        if not actions and not recall:
            if ids:
                pending.update(ids)
            continue
        if pending and ids and groups:
            groups[-1][0].update(pending)
            pending = set()
        current = ids | pending or current
        pending = set()
        groups.append((current, actions, recall, clause))
    if pending:
        if not groups:
            raise ValueError("Укажите, что изменить в партии.")
        groups[-1][0].update(pending)
    plan = {}
    for ids, actions, recall, clause in groups:
        for i in sorted(ids - excluded):
            item = plan.setdefault(i, dict(actions=set(), amount=1.0, remembered=False))
            if recall:
                saved = preferences.get(key(tracks[i]))
                if not saved or not saved["actions"] or not set(saved["actions"]) <= rules.keys():
                    raise ValueError(f"Для партии №{i} ещё нет сохранённых настроек.")
                item["actions"].update(saved["actions"])
                item["amount"] = min(1.65, max(0.25, saved["amount"]))
                item["remembered"] = True
            item["actions"].update(actions)
            if re.search(DEGREE, clause):
                item["amount"] = 0.55
            elif re.search(STRONG, clause):
                item["amount"] = 1.35
    if not plan:
        raise ValueError("Не удалось определить правку. Например, «бас плотнее, а мелодию мягче».")
    if sum("counter" in p["actions"] for p in plan.values()) > 1:
        raise ValueError("Выберите одну партию для контрмелодии.")
    return plan
