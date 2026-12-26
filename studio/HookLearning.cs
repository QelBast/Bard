using Avalonia.Controls;
using Avalonia.Threading;
using System.Text.Json;
using static BardStudio.Palette;
namespace BardStudio;

internal record HookChoice(Recipe Recipe, int[][] Notes, bool Learn);
internal record HookVote(string Genre, int[][] Notes, int[][]? Other, int Vote);

public partial class MainWindow
{
    internal string HookFile => Path.Combine(UserHome, "hook-votes.json");
    internal List<HookVote> HookVotes() => File.Exists(HookFile) ? JsonSerializer.Deserialize<List<HookVote>>(File.ReadAllText(HookFile), Taste.Options) ?? [] : [];
    static string Fingerprint(int[][]? notes) => JsonSerializer.Serialize(notes);
    internal int RecordHook(string genreId, int[][] notes, int[][]? other, int vote)
    {
        var rows = HookVotes();
        var a = Fingerprint(notes); var b = Fingerprint(other);
        if (a == b) throw new InvalidOperationException("Для сравнения выберите разные мелодии.");
        rows.RemoveAll(r => r.Genre == genreId && ((Fingerprint(r.Notes) == a && Fingerprint(r.Other) == b) || (Fingerprint(r.Notes) == b && Fingerprint(r.Other) == a)));
        if (vote != 0) rows.Add(new(genreId, notes, other, vote));
        var keep = rows.Where(r => r.Genre != genreId).Concat(rows.Where(r => r.Genre == genreId).TakeLast(256)).ToList();
        WriteHookVotes(keep);
        return keep.Count(r => r.Genre == genreId);
    }
    void WriteHookVotes(List<HookVote> votes)
    {
        Directory.CreateDirectory(UserHome);
        var tmp = HookFile + Guid.NewGuid() + ".tmp";
        try { File.WriteAllText(tmp, JsonSerializer.Serialize(votes, Taste.Options)); File.Move(tmp, HookFile, true); }
        finally { File.Delete(tmp); }
    }
    internal static int[][] EditedHook(StudioSession s)
    {
        var selected = s.Selection.Count > 0;
        var from = selected ? s.Selection.Min(n => n.Start) / s.Song.Bar : s.Page;
        var start = from * s.Song.Bar;
        var line = selected ? s.Selection.AsEnumerable() : s.Part.Notes.Where(n => n.Start >= start && n.Start < start + 7680);
        var notes = new List<int[]>();
        int stop = 0;
        foreach (var n in line.OrderBy(n => n.Start))
        {
            int at = (n.Start - start + 60) / 120;
            int end = Math.Clamp((n.End - start + 60) / 120, 0, 64);
            if (at >= 64 || at < stop || n.Pitch < 2 || n.End > start + 7680 && selected)
                throw new InvalidOperationException("Выберите до четырёх тактов одной мелодии без наложений.");
            stop = Math.Max(at + 1, end);
            notes.Add([at, n.Pitch, stop - at]);
        }
        if (notes.Count == 0 || s.Part.Role == "drums") throw new InvalidOperationException("Выделите ноты мелодии или откройте её в редакторе.");
        return notes.ToArray();
    }
    internal async Task LearnHooks()
    {
        if (job != null) return;
        Stop();
        var song = session.Song;
        var report = song.HookComposer;
        var all = new List<HookTake>();
        var labels = new List<string>();
        if (report?.Candidates is { Length: > 0 and <= 8 })
        {
            foreach (var t in report.Candidates)
            {
                if (t?.Notes is not { Length: > 0 and <= 64 } || t.Notes.Any(n => n is not [>= 0 and < 64, >= 2 and <= 127, >= 1 and <= 64] || n[0] + n[2] > 64)) continue;
                all.Add(t); labels.Add("Вариант " + all.Count);
            }
        }
        string detail;
        try
        {
            var edited = EditedHook(session);
            all.Add(new(0, 0, 0, 0, 0, 0, edited));
            labels.Add(session.Selection.Count > 0 ? "Выделенные ноты" : "Из редактора");
            detail = session.Selection.Count > 0 ? "Выделение приведено к сетке 1/16." : $"Из редактора · {Ru(session.Part.Name)}, с такта {session.Page + 1}, до 4 тактов, сетка 1/16.";
        }
        catch (Exception e) { detail = e.Message; }
        if (all.Count == 0) { Message(detail); return; }
        var dlg = Popup("Сравнить и перестроить", 598);
        int g = Array.IndexOf(Recipe.Genres, report?.Genre);
        if (g < 0) g = genre.SelectedIndex;
        var style = List(Recipe.Labels, g);
        var notice = Txt("", 13, Mint);
        var state = Txt("", 13, Muted);
        void Status()
        {
            try
            {
                int count = HookVotes().Count(v => v.Genre == Recipe.Genres[style.SelectedIndex]);
                state.Text = $"Оценок в жанре · {count}   /   " + (Composer.Enabled ? "Обучение включено" : "Влияние выключено в «Мой вкус»");
            }
            catch (Exception e) { notice.Text = e.Message; }
        }
        style.SelectionChanged += (_, _) => Status(); Status();
        var listen = new Player();
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(70) };
        StudioSession? audition = null;
        void StopAudio() { timer.Stop(); listen.Stop(); audition = null; }
        timer.Tick += (_, _) =>
        {
            if (audition == null) return;
            listen.Tick(audition);
            if (!listen.Playing) { notice.Text = listen.Error ?? "Прослушивание завершено."; StopAudio(); }
        };
        dlg.Closed += (_, _) => StopAudio();
        var learn = new CheckBox { Content = "Запомнить выбранный мотив", IsChecked = Composer.Enabled };
        var choices = new[] { List(labels.ToArray(), 0), List(labels.ToArray(), Math.Min(1, all.Count - 1)) };
        void Vote(int side, int value, bool pair)
        {
            try
            {
                RecordHook(Recipe.Genres[style.SelectedIndex], all[choices[side].SelectedIndex].Notes,
                    pair ? all[choices[1 - side].SelectedIndex].Notes : null, value);
                notice.Text = value == 0 ? "Оценка снята." : "Оценка сохранена для следующих генераций.";
                Status();
            }
            catch (Exception e) { notice.Text = e.Message; }
        }
        HookChoice? choice = null;
        Control Card(int side)
        {
            var picker = choices[side]; picker.VerticalAlignment = Avalonia.Layout.VerticalAlignment.Center;
            var chart = new Border();
            var letter = side == 0 ? "A" : "B";
            HookTake Selected() => all[picker.SelectedIndex];
            void Draw() { chart.Child = HookShape(Selected(), side == 0 ? Mint : Accent); }
            picker.SelectionChanged += (_, _) => Draw(); Draw();
            void Play()
            {
                StopAudio();
                try
                {
                    audition = HookPreview(Selected(), song.Tempo);
                    listen.Start(audition, false, Environment.GetCommandLineArgs().Contains("--check"));
                    timer.Start(); notice.Text = "Звучит " + letter;
                }
                catch (Exception e) { StopAudio(); notice.Text = e.Message; }
            }
            async void Build()
            {
                StopAudio();
                try
                {
                    var r = Read();
                    int m = Array.IndexOf(Recipe.Modes, report?.Scale);
                    var recipe = r with
                    {
                        Genre = style.SelectedIndex,
                        Tempo = song.Bpm is >= 40 and <= 220 ? song.Bpm : r.Tempo,
                        Key = report?.Tonic is >= 0 and <= 11 ? report.Tonic.Value : r.Key,
                        Mode = m >= 0 ? m : r.Mode,
                        Bars = session.Length is >= 64 and <= 256 && session.Length % 4 == 0 ? session.Length : r.Bars,
                        Seed = Random.Shared.Next(1, 99999999)
                    };
                    if (!await Confirm($"Создать {recipe.Bars} тактов вокруг {letter}? Исходник сохранится в «Версиях».", dlg)) return;
                    choice = new(recipe, Selected().Notes, learn.IsChecked == true); dlg.Close();
                }
                catch (Exception e) { notice.Text = e.Message; }
            }
            return PanelBox(Stack("48,60,42,44,46",
                Line("*,70", picker, Btn("▶  " + letter, Play)), chart,
                Row(Btn("Нравится", () => Vote(side, 1, false)), Btn("Не моё", () => Vote(side, -1, false)), Btn("Снять", () => Vote(side, 0, false), "plain")),
                Btn("Предпочитаю " + letter, () => Vote(side, 1, true)),
                Btn("Перестроить вокруг " + letter, Build, "primary")), new(14, 8), "#20272A");
        }
        dlg.Content = PanelBox(Stack("48,44,36,262,48,42,*,46",
            Line("*,176", Txt("Сравнить и перестроить", 22, Text, true), style),
            Txt(detail, 13, Muted), state, Line("*,*", Card(0), Card(1)),
            Line("*,Auto", learn, Btn("Снять сравнение A/B", () => Vote(0, 0, true), "plain")),
            Txt("«Предпочитаю» сравнивает A и B. «Нравится» и «Не моё» оценивают одну фразу.", 13, Muted),
            notice, Line("Auto,*,Auto,Auto", Btn("Очистить оценки жанра", async () =>
            {
                if (!await Confirm("Удалить все оценки мотивов выбранного жанра?", dlg)) return;
                try { WriteHookVotes(HookVotes().Where(v => v.Genre != Recipe.Genres[style.SelectedIndex]).ToList()); Status(); notice.Text = "Оценки жанра удалены."; } catch (Exception e) { notice.Text = e.Message; }
            }, "plain"), new Border(), Btn("Стоп", () => { StopAudio(); notice.Text = "Остановлено."; }), Btn("Закрыть", dlg.Close))), new(22), Bg);
        await dlg.ShowDialog(this);
        if (choice != null && song == session.Song) await Generate(choice: choice);
    }
}
