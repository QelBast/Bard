"""Local, self-contained report. Audio links point only into the job's stems folder."""

import re
from html import escape


def write_report(path, reports, patch=None):
    blocks = [
        """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bard Trainer · Анализ партий</title>
<style>body{background:#101416;color:#edf5f4;max-width:1050px;margin:4vw auto;padding:1rem;font:16px system-ui}
small,h3{color:#76dfcc}h1{font-size:2.2rem}h2{overflow-wrap:anywhere}p{color:#bac8ce}
section{margin:36px 0;padding:24px;background:#191e22;border-radius:15px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
audio{width:100%;margin-top:9px}.strip{display:flex;gap:4px;margin:8px 0 16px}
i{flex:1;height:24px;border-radius:4px}i:nth-child(4n+1){margin-left:6px}
.table{display:grid;grid-template-columns:repeat(8,1fr);gap:5px}
span{background:#263236;padding:10px;border-radius:6px}small{display:block;margin-bottom:3px}
@media(max-width:800px){.table{grid-template-columns:repeat(4,1fr)}}
@media(max-width:500px){.table{grid-template-columns:repeat(2,1fr)}}</style>
<small>BARD TRAINER &nbsp; / &nbsp; 4.6</small><h1>Анализ партий</h1>
<p>Оценки для постоянного темпа и размера 4/4. Яркость показывает силу акцента. Нумерация шагов начинается с предполагаемой сильной доли.</p>"""
    ]
    if patch is not None:
        blocks.append(
            "<section><h2>Тембр баса</h2><p>Оценка для синтезатора Bard по выделенным партиям. В Studio сила переноса задаётся регулятором «Звучание».</p>"
        )
        for title, value in zip(
            ["Форма волны", "Индекс FM", "Яркость", "Насыщение", "Движение"], patch, strict=True
        ):
            blocks.append(
                f'<p>{title} · {value:.0%}</p><i style="display:block;width:{value:.2%};background:#76dfcc;height:6px"></i>'
            )
        blocks.append("</section>")
    for r in reports:
        folder = int(r["folder"])
        key = r.get("cache")
        prefix = f"stems/{folder:03}"
        if key:
            if not re.fullmatch("[a-f0-9]{64}", key):
                raise ValueError("Проверьте ключ кэша")
            prefix = "../.bard-stems34/" + key
            blocks.append(
                "<p>Аудио хранится в кэше. После очистки диаграммы останутся доступны, а плеерам потребуется повторное разделение.</p>"
            )
        blocks.append(
            f'<section><h2>{escape(r["file"])}</h2><h3>{r["bpm"]} BPM · {escape(r["key"] or "лад не определён")} · активность баса {r["activity"]:.0%} · медиана высоты MIDI {r["median_note"] or "—"}</h3><div class="grid">'
        )
        for part, title in (
            ("drums", "Ударные"),
            ("bass", "Бас"),
            ("other", "Инструменты"),
            ("vocals", "Вокал"),
        ):
            blocks.append(
                f'<div>{title}<audio controls preload="none" src="{prefix}/{part}.wav"></audio></div>'
            )
        blocks.append("</div><h3>Акценты на 16 шагах</h3>")
        for key, title, color in (("drums", "Ударные", "#76dfcc"), ("bass", "Бас", "#ffb774")):
            blocks.append(title + '<div class="strip">')
            for i, v in enumerate(r[key], 1):
                blocks.append(
                    f'<i title="{i} · {v:.0%}" style="background:{color};opacity:{0.1 + 0.9 * v:.3f}"></i>'
                )
            blocks.append("</div>")
        if "lanes" in r:
            blocks.append("<h3>Атаки по партиям</h3>")
            for lane, title in zip(
                r["lanes"], ["Бочка", "Малый / хлопок", "Хай-хэт", "Бас"], strict=True
            ):
                blocks.append(title + '<div class="strip">')
                for i, v in enumerate(lane, 1):
                    blocks.append(
                        f'<i title="{i} · {v:.0%}" style="background:#8cbfff;opacity:{0.1 + 0.9 * v:.3f}"></i>'
                    )
                blocks.append("</div>")
        blocks.append(
            '<h3>Последовательность аккордов</h3><p>Одна ячейка на половину такта. Прочерк означает, что аккорд не определён.</p><div class="table">'
        )
        for item in r["timeline"]:
            seconds = item["seconds"]
            blocks.append(
                f"<span><small>{int(seconds // 60)}:{seconds % 60:05.2f}</small>{escape(item['chord'] or '—')}</span>"
            )
        blocks.append("</div></section>")
    path.write_text("".join(blocks) + "</html>", encoding="utf8")
