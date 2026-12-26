using System.Text.Json;
using System.Text.RegularExpressions;
using Avalonia.Controls;
using static BardStudio.Palette;

namespace BardStudio;

internal sealed record AssistantNet(Dictionary<string, int> Vocab, double[][] First, double[] Bias, double[][] Last, double[] Offset)
{
    static readonly Lazy<AssistantNet> Instance = new(() =>
    {
        using var file = typeof(AssistantNet).Assembly.GetManifestResourceStream("assistant.json")!;
        return JsonSerializer.Deserialize<AssistantNet>(file, Taste.Options)!;
    });
    internal static int Classify(string text)
    {
        var m = Instance.Value;
        var features = new HashSet<int>();
        foreach (Match match in Regex.Matches(text.ToLowerInvariant().Replace('ё', 'е'), "[а-яa-z]+"))
        {
            var w = "_" + match.Value + "_";
            for (int k = 3; k <= 4; k++)
                for (int i = 0; i + k <= w.Length; i++)
                    if (m.Vocab.TryGetValue(w.Substring(i, k), out int feature)) features.Add(feature);
        }
        if (features.Count < 6) return -1;
        var hidden = m.Bias.ToArray();
        var scale = 1 / Math.Sqrt(features.Count);
        foreach (int id in features)
            for (int j = 0; j < hidden.Length; j++) hidden[j] += scale * m.First[id][j];
        var scores = m.Offset.ToArray();
        for (int i = 0; i < scores.Length; i++)
            for (int j = 0; j < hidden.Length; j++) scores[i] += Math.Max(0, hidden[j]) * m.Last[i][j];
        double best = scores.Max();
        int predicted = Array.IndexOf(scores, best);
        return predicted == 24 || scores.Sum(s => Math.Exp(s - best)) > 1.32 ? -1 : predicted;
    }
}

public partial class MainWindow
{
    internal sealed partial class ChatWindow
    {
        readonly CancellationTokenSource cancel = new();
        readonly Button reviewAction;
        readonly MainWindow owner;
        Song project => owner.session.Song;
        internal Finding? Target;
        internal async Task OpenFinding()
        {
            if (Target == null) return;
            var before = owner.session.Revision;
            await owner.OpenCopilot(finding: Target, owner: this);
            if (before != owner.session.Revision)
            {
                Target = null; reviewAction.IsEnabled = false; report = null;
                Say("Партия изменена. Повторите анализ, чтобы проверить результат. В редакторе доступна отмена.");
            }
        }
        Report? report;
        internal async Task Ask(string text)
        {
            if (!input.IsEnabled || string.IsNullOrWhiteSpace(text)) return;
            var intent = AssistantNet.Classify(text);
            if (intent < 20) { Send(text); return; }
            Say(text, true);
            input.IsEnabled = false;
            var prefix = Path.Combine(Path.GetTempPath(), "bard-assistant-" + Guid.NewGuid().ToString("N"));
            try
            {
                if (project.Tracks.All(t => t.Notes.Count == 0)) { Say("В проекте пока нет нот. Откройте MIDI или создайте трек."); return; }
                if (report == null)
                {
                    Say("Проверяю гармонию и партии открытого проекта…");
                    project.Save(prefix + ".bard");
                    File.WriteAllText(prefix + ".json", "{\"review\":true}");
                    await Backend.Run(["-m", "bard.copilot", prefix + ".bard", prefix + ".json", prefix + ".out"], cancel.Token);
                    if (cancel.IsCancellationRequested) return;
                    report = JsonSerializer.Deserialize<Report>(File.ReadAllText(prefix + ".out"), Taste.Options)!;
                }
                var scope = Regex.IsMatch(text, "куплет", RegexOptions.IgnoreCase) ? "Verse" : Regex.IsMatch(text, "припев", RegexOptions.IgnoreCase) ? "Chorus" : Regex.IsMatch(text, "дроп", RegexOptions.IgnoreCase) ? "Drop" : "Full";
                var marks = project.Markers().OrderBy(x => x.Tick).ToArray();
                int pos = Array.FindIndex(marks, x => x.Label == scope);
                Target = null; reviewAction.IsEnabled = false;
                if (scope != "Full" && pos < 0) { Say("У проекта нет такой метки секции. Спросите про трек целиком."); return; }
                int first = scope == "Full" ? 1 : marks[pos].Tick / project.Bar + 1;
                int last = scope == "Full" || pos + 1 >= marks.Length ? report.Chords.Length : marks[pos + 1].Tick / project.Bar;
                var issues = report.Issues.Where(f => f.First <= last && f.Last >= first).ToArray();
                var gaps = report.Gaps.Where(f => f.First <= last && f.Last >= first && project.Tracks[f.Index].Role != "drums").ToArray();
                var head = $"Проект  ·  Такты {first}–{last}  ·  {project.Bpm} BPM  ·  Вероятная тональность {report.Key}";
                if (intent == 21)
                {
                    Say(head + "\n" + string.Join("   ", report.Chords.Skip(first - 1).Take(Math.Min(8, last - first + 1)).Select((c, i) => $"{first + i} · {c}")));
                    return;
                }
                var hit = intent == 23 ? gaps.FirstOrDefault() : issues.FirstOrDefault() ?? (intent == 20 ? gaps.FirstOrDefault() : null);
                if (hit == null) { Say(head + "\n" + (intent == 22 ? "Долгих малых секунд и низких унисонов не нашла." : intent == 23 ? "Пустых тактов в мелодических партиях не нашла." : "Явных конфликтов и пропусков не нашла. Попробуйте развить тему.")); return; }
                var item = hit with { First = Math.Max(first, hit.First), Last = Math.Min(last, hit.Last) };
                Target = item;
                string name = Ru(project.Tracks[item.Index].Name) + (item.Other > 0 ? " и " + Ru(project.Tracks[item.Other].Name) : "");
                string reason = item.Other > 0 ? "Послушайте это созвучие. Если напряжение лишнее, сравните варианты исправления." : "Пауза может быть намеренной. Сравните варианты заполнения с оригиналом.";
                string range = item.First == item.Last ? $"Такт {item.First}" : $"Такты {item.First}–{item.Last}";
                Say(head + $"\n{range}  ·  {name}\n{item.Text}. {reason}");
                reviewAction.Content = $"Варианты для т. {item.First}  ›";
                reviewAction.IsEnabled = true;
            }
            catch (OperationCanceledException) { }
            catch (Exception e) { Say(e.Message); }
            finally
            {
                foreach (var suffix in new[] { ".bard", ".json", ".out" }) File.Delete(prefix + suffix);
                input.IsEnabled = true;
            }
        }
    }
}
