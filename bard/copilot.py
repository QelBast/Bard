"""Local fragment proposals. Inputs are immutable and preview notes are absolute ticks."""

import argparse
import json
import re
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .core import Project
from .generate import Engine, Sampler
from .intent import key, resolve
from .score_review import fill, repair, review
from .tokens import BAR, FIELDS, MASK, METER, NOTE, TEMPO, row
from .workshop import MEASURE

RULES = {
    "repair": (
        r"исправь конфликт|устрани конфликт|разреши конфликт|убери диссонанс",
        "устранение конфликтов",
    ),
    "fill": (r"заполн|заполни|дополни пауз|вставь в пауз", "заполнение пауз"),
    "counter": (r"контр[ -]?мелод|втор(?:ую|ой) (?:мелоди|голос)|подголос", "контрмелодия"),
    "vary": (
        r"освеж|обыграй|интереснее|разв[иео]|разнообраз|вариац|вариант|переигр|перепиш|измени (?:мелод|тем)|сочини|нов(?:ая|ую) мелод",
        "развитие темы",
    ),
    "kick_sync": (r"под бочк|в такт (?:с )?бочк|вместе с бочк", "акценты по бочке"),
    "hard": (
        r"жирне|ударист|поувесист|пробив|панч|хлест|поуверенн|агрес|жестч|напорист|мощн|энергич|драйв|акцент|резч",
        "акценты",
    ),
    "soft": (r"смягч|деликат|бархат|мяг|плавн|спокой|нежн|расслаб", "мягкая игра"),
    "loud": (r"на первый план|выдвин|прибав|подними громкость|громч|громк|усиль", "громче"),
    "quiet": (r"на задний план|убав|приглуш|потише|ослаб|тише", "тише"),
    "dense": (r"плотн|чаще|больше нот|добавь нот|насыщенн|ускор|оживи", "больше нот"),
    "sparse": (
        r"разред|реже|пореж|упрост|проще|меньше нот|убери лишн|свободнее|пространств|воздух",
        "меньше нот",
    ),
    "staccato": (r"стаккат|стакат|короч|укорот|отрывист", "короче"),
    "legato": (r"легато|удлин|длиннее|связн", "длиннее"),
    "swing": (r"свинг|синкоп|грув|кач[ае]", "смещение слабых долей"),
    "rise": (r"нарастан|нараст|напряж|перед дроп|к дроп|кульминац", "нарастание"),
    "human": (
        r"человеч|живе|живее|очеловеч|выразит|живой|естествен|живости|менее механич",
        "живая динамика",
    ),
}


def parse(prompt):
    text = " ".join(prompt.lower().replace("ё", "е").split())
    if re.search(r"\b(?:не|без)\b", text):
        raise ValueError("Опишите только нужное изменение, без отрицаний.")
    actions = {key for key, (pattern, _) in RULES.items() if re.search(pattern, text)}
    if not actions:
        raise ValueError(
            "Не распозналась команда. Попробуйте «мягче», «плотнее» или «развей тему»."
        )
    return validate(actions)


def validate(actions):
    for group in [
        {"dense", "sparse"},
        {"soft", "hard"},
        {"quiet", "loud"},
        {"legato", "staccato"},
        {"hard", "quiet"},
        {"loud", "soft"},
    ]:
        if group <= actions:
            raise ValueError("В запросе противоположные команды. Уточните, какой результат нужен.")
    return actions


def rhythm(source, actions, strength, rng, end):
    starts = sorted({n.start for n in source})
    if "sparse" in actions and len(starts) < 2:
        raise ValueError("Для упрощения выделите несколько нот.")
    keep = set(starts)
    if "sparse" in actions:
        ranked = sorted(starts[1:], key=lambda t: (min(t % 480, 480 - t % 480) < 35, rng.random()))
        keep.difference_update(ranked[: max(1, round(len(starts) * strength * 0.68))])
    result = []
    for n in source:
        if n.start not in keep:
            continue
        later = [m.start for m in source if m.start > n.start and m.pitch == n.pitch]
        boundary = min(later, default=end)
        delta = 0
        if "swing" in actions and (n.start + 60) // 120 % 4:
            delta = round(54 * strength)
        if "human" in actions:
            delta += rng.randint(0, round(18 * strength) + 1)
        start = min(n.start + delta, boundary - 1)
        length = n.end - n.start
        if "staccato" in actions or "hard" in actions:
            length = max(1, round(length * (1 - 0.62 * strength)))
        if "legato" in actions or "soft" in actions:
            length += round(min(240, boundary - n.end) * strength)
        stop = min(boundary, start + length)
        note = replace(n, start=start, end=stop)
        dense = "dense" in actions or "rise" in actions and n.start >= starts[len(starts) // 2]
        if dense and stop - start >= 60 and (n.start == starts[-1] or rng.random() < strength):
            split = start + round((stop - start) * (0.62 - 0.24 * strength))
            result.append(replace(note, end=split))
            result.append(replace(note, start=split, velocity=max(1, n.velocity - 9)))
        else:
            result.append(note)
    return sorted(result)


def rewrite(song, index, notes, actions, strength, seed, engine):
    """Condition on preceding notes and the source motif, then score harmonically plausible pitches."""
    sampler = Sampler(seed, 0.65 + 0.55 * strength, 9, 0.95)
    counter = "counter" in actions
    if counter:
        # A monophonic response in the gaps between the main accents.
        line = list({n.start: n for n in notes}.values())
        line = [
            replace(n, end=min(n.end, line[i + 1].start)) if i + 1 < len(line) else n
            for i, n in enumerate(line)
        ]
        notes = [
            replace(n, start=n.start + min(n.end - n.start - 1, round(100 * strength)))
            for n in line
        ]
    elif len({n.start for n in notes}) != len(notes) or any(
        a.end > b.start for a, b in zip(notes, notes[1:])
    ):
        raise ValueError(
            "Для развития темы выберите одноголосную мелодию или добавьте контрмелодию."
        )
    if len(notes) > 512:
        raise ValueError("Выберите фразу до 512 нот.")
    track = song.tracks[index]
    origin = notes[0].start // MEASURE * MEASURE
    center = int(np.median([n.pitch for n in notes]))
    bias = (-7 if center >= 61 else 7) if counter else 0
    center += bias
    context = [n for n in track.notes if origin - 2 * MEASURE <= n.start < notes[0].start]
    harmony = [
        n
        for t in song.tracks
        if t != track and t.role != "drums"
        for n in t.notes
        if n.start < notes[-1].end and n.end > origin
    ]
    pcs = Counter(n.pitch % 12 for n in notes + context + harmony)
    scale = max(
        ({(root + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)} for root in range(12)),
        key=lambda ks: sum(pcs[k] for k in ks),
    )
    bpm = round(
        60000000 / next(e["tempo"] for e in song.tracks[0].events if e["type"] == "set_tempo")
    )

    def token(n, b):
        return row(
            NOTE,
            b,
            track=2,
            channel=1,
            instrument=41,
            role=1,
            position=1 + (n.start % MEASURE) // 20,
            duration=min(1537, 1 + round((n.end - n.start) / 20)),
            pitch=n.pitch + 1,
            velocity=n.velocity,
            attack_delta=11,
            end_delta=11,
        )

    previous = center
    out = []
    current = None
    for j, n in enumerate(notes):
        bar = n.start // MEASURE
        if bar != current or engine.index >= engine.cache.shape[-2] - 2:
            current = bar
            engine.reset()
            engine.push(row(TEMPO, bpm=bpm, position=1))
            engine.push(row(METER, numerator=4, denominator=4, position=1))
            past = context + out
            for k in range(2):
                engine.push(row(BAR, k))
                for m in [m for m in past if m.start // MEASURE == bar - 2 + k][-48:]:
                    engine.push(token(m, k))
            engine.push(row(BAR, 2))
            for m in [m for m in notes if m.start // MEASURE == bar][:48]:
                engine.push(token(m, 2))
            engine.push(row(BAR, 3))
            engine.push(row(MASK, 3, track=2, role=1))
            logits = engine.push([0] * len(FIELDS))
        chord = {m.pitch % 12 for m in harmony if m.start <= n.start + 30 and m.end > n.start}
        pool = [
            p
            for p in range(max(0, center - 10), min(127, center + 10) + 1)
            if p % 12 in scale | chord and (not counter or abs(p - n.pitch) >= 3)
        ]
        target = n.pitch + bias
        raw = logits["pitch"]
        local = raw[np.array(pool) + 1]
        scores = np.clip((raw - local.mean()) / max(1.0, local.std()), -2, 2)
        prior = [
            -0.16 * abs(p - previous)
            - (0.56 - 0.39 * strength) * abs(p - target)
            - 1.6 * (p == previous)
            + 1.9 * (p % 12 in chord)
            + 1.6 * (counter and abs(p - n.pitch) % 12 in (3, 4, 7, 8, 9))
            + 1.3 * (j == len(notes) - 1 and p % 12 == notes[0].pitch % 12)
            for p in pool
        ]
        pitch = sampler.draw(scores, pool, prior)
        previous = pitch
        m = replace(n, pitch=pitch)
        out.append(m)
        logits = engine.push(token(m, 3))
    return out


def propose(
    song,
    index,
    start,
    end,
    prompt,
    seed,
    model=Path("runs/mixed-v2.int8.onnx"),
    *,
    actions=None,
    amount=1.0,
):
    import random

    if not 0 < index < len(song.tracks) or not 0 <= start < end <= song.tracks[0].end:
        raise ValueError("Проверьте границы фрагмента.")
    actions = parse(prompt) if actions is None else validate(actions)
    track = song.tracks[index]
    if track.role not in ("bass", "unknown") and re.search(
        r"\bбас(?:а|у|ом|е|ов\w*)?\b", prompt.lower()
    ):
        raise ValueError("Для правки баса выберите басовую партию.")
    if "repair" in actions:
        if len(actions) != 1:
            raise ValueError("Исправьте конфликты отдельно от остальных правок.")
        return repair(song, index, start, end)
    if "fill" in actions:
        if len(actions) != 1:
            raise ValueError("Заполните паузы отдельно от остальных правок.")
        return fill(song, index, start, end, seed)
    source = sorted(n for n in track.notes if start <= n.start and n.end <= end)
    if not source:
        raise ValueError("В этом диапазоне нет целых нот. Расширьте выделение или смените партию.")
    if len(source) > 2048:
        raise ValueError("Сократите выделение до 2048 нот.")
    counter = "counter" in actions
    neural = bool(actions & {"counter", "vary"})
    if neural and track.role == "drums":
        raise ValueError("Для ударных попробуйте «плотнее», «мягче» или «добавь свинг».")
    outside = [n for n in track.notes if n.start < start < n.end or n.start < end < n.end]
    if neural and not counter and outside:
        raise ValueError("Расширьте границы, чтобы не разрезать звучащие ноты.")
    if "kick_sync" in actions:
        kicks = sorted(
            {
                n.start
                for t in song.tracks[1:]
                for n in t.notes
                if start <= n.start < end
                and (key(t) == "kick" or t.role == "drums" and n.pitch in (35, 36))
            }
        )
        if not kicks:
            raise ValueError("В выделении нет бочки для согласования акцентов.")
    engine = Engine(model) if neural else None
    names = ["Деликатно", "Умеренно", "Смело"]
    result = []
    seen = {tuple(source)}
    for i, strength in enumerate([0.32, 0.61, 0.94]):
        strength = min(1.0, strength * amount)
        for attempt in range(5):
            subseed = seed + 101 * i + attempt
            rng = random.Random(subseed)
            notes = rhythm(source, actions, strength, rng, end)
            if neural:
                notes = rewrite(song, index, notes, actions, strength, subseed, engine)
            transformed = []
            for n in notes:
                pos = (n.start - start) / (end - start)
                boost = 0
                if actions & {"soft", "quiet"}:
                    boost -= 34
                if actions & {"hard", "loud"}:
                    boost += 30
                if "kick_sync" in actions:
                    pos_k = bisect_left(kicks, n.start - 60)
                    boost += 27 if pos_k < len(kicks) and kicks[pos_k] <= n.start + 60 else -13
                if "hard" in actions:
                    boost += 9 if n.start % 480 < 60 else -4
                if "rise" in actions:
                    boost += 55 * pos - 21
                if "human" in actions:
                    boost += rng.randint(-19, 19)
                if counter:
                    boost -= 16
                velocity = min(127, max(1, n.velocity + round(boost * strength)))
                transformed.append(replace(n, velocity=velocity))
            candidate = tuple(sorted(transformed))
            if candidate in seen:
                continue
            if not counter and any(
                n.pitch == m.pitch
                and n.channel == m.channel
                and n.start < m.end
                and m.start < n.end
                for n in candidate
                for m in outside
            ):
                continue
            seen.add(candidate)
            result.append(
                dict(name=names[i], strength=strength, notes=[asdict(n) for n in candidate])
            )
            break
    if len(result) < 2:
        raise ValueError(
            "Не хватает различий для сравнения. Выберите больше нот или добавьте ещё одно пожелание."
        )
    return dict(
        counter=counter,
        neural=neural,
        summary=" · ".join(v[1] for k, v in RULES.items() if k in actions),
        variants=result,
    )


def contextual(song, index, start, end, prompt, seed, preferences=None):
    plan = resolve(song, index, start, end, prompt, RULES, preferences or {})
    parts = []
    for i, item in plan.items():
        try:
            data = propose(
                song,
                i,
                start,
                end,
                "",
                seed + 997 * i,
                actions=item["actions"],
                amount=item["amount"],
            )
        except ValueError as exc:
            raise ValueError(f"Партия №{i}. {exc}") from exc
        prefix = "по памяти · " if item["remembered"] else ""
        if item["amount"] != 1:
            prefix += f"{item['amount']:.0%} · "
        data["summary"] = prefix + data["summary"]
        parts.append(
            dict(index=i, key=key(song.tracks[i]), actions=sorted(item["actions"]), **data)
        )
    # Keep strengths aligned if an edit saturates and cannot produce three distinct takes.
    common = set.intersection(*[{v["name"] for v in p["variants"]} for p in parts])
    if len(common) < 2:
        raise ValueError("Слишком мало совместных вариантов. Расширьте выделение.")
    for p in parts:
        p["variants"] = [v for v in p["variants"] if v["name"] in common]
    return dict(parts=parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf8"))
    song = Project.load(args.project)
    transition = re.fullmatch(
        r"Доработай переход к такту (\d+)", request.get("prompt", "").strip(), re.I
    )
    if request.get("review"):
        from .producer import inspect

        response = dict(review(song), transitions=inspect(song))
    elif transition and not request.get("genre"):
        from .producer import produce

        response = produce(song, request["start"], request["end"], int(transition[1]))
    elif request.get("genre"):
        from .session_player import session

        response = session(song, **request)
    else:
        request.pop("ensemble", None)
        request.pop("genre", None)
        request.pop("library", None)
        response = contextual(song, **request)
    args.out.write_text(json.dumps(response, ensure_ascii=False), encoding="utf8")
