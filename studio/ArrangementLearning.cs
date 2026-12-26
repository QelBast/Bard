using System.Text.Json;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;
namespace BardStudio;

internal record ArrangementEdit(string Genre, int Track, string Section, int Phase, double[] Delta);
internal record LearnedSound(string Genre, int Track, string Instrument);
internal record LearnedSection(string Name, int Bars);
internal record LearnedForm(string Genre, LearnedSection[] Sections);
internal record ArrangementProfile(int Version, int Strength, List<ArrangementEdit> Examples)
{
    public List<LearnedSound> Sounds { get; init; } = [];
    public List<LearnedForm> Forms { get; init; } = [];
    internal static readonly string[] Sections = ["Intro", "Verse", "Chorus", "Build", "Drop", "Breakdown", "Outro"];
    public static ArrangementProfile Read(string file)
    {
        if (!File.Exists(file)) return new(1, 80, []);
        if (new FileInfo(file).Length > 8_000_000) throw new InvalidDataException("Слишком большой профиль.");
        var p = JsonSerializer.Deserialize<ArrangementProfile>(File.ReadAllText(file), Taste.Options);
        if (p is not { Version: 1, Strength: >= 0 and <= 100, Examples.Count: <= 4096 } || p.Examples.Any(e =>
          e == null || !Recipe.Genres.Contains(e.Genre) || e.Track is < 1 or > 11 || !Sections.Contains(e.Section) || e.Phase is < 0 or > 3 ||
          e.Delta is not { Length: 20 } || e.Delta.Any(d => !double.IsFinite(d) || Math.Abs(d) > 4)))
            throw new InvalidDataException("Проверьте версию профиля аранжировки.");
        if (p.Sounds == null || p.Sounds.Count > Recipe.Genres.Length * 11 || p.Forms == null || p.Forms.Count > Recipe.Genres.Length ||
           p.Sounds.Any(v => v == null || !Recipe.Genres.Contains(v.Genre) || v.Track is < 1 or > 11 || !MainWindow.Sounds.Any(t => t.Id == v.Instrument)) ||
           p.Forms.Any(v => v == null || !Recipe.Genres.Contains(v.Genre) || v.Sections is not { Length: > 0 and <= 64 } || v.Sections.Any(b => b == null || !Sections.Contains(b.Name) || b.Bars is < 4 or > 256 || b.Bars % 4 != 0) || v.Sections.Sum(b => b.Bars) is < 64 or > 256))
            throw new InvalidDataException("Проверьте тембры и секции профиля.");
        return p;
    }
    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var tmp = path + Guid.NewGuid() + ".tmp";
        try { File.WriteAllText(tmp, JsonSerializer.Serialize(this, Taste.Options)); File.Move(tmp, path, true); }
        finally { File.Delete(tmp); }
    }
}

public partial class StudioSession
{
    internal static readonly string[] Standard = ["Kick", "Snare", "Hats", "Percussion", "Synth Bass", "Arpeggio", "Synth Stabs", "Lead", "Atmosphere", "Countermelody", "Inner Voice"];
    internal bool CanArrange => Song.Tracks.Skip(1).Select(t => t.Name).SequenceEqual(Standard)
        && Length is >= 64 and <= 256 && Length % 4 == 0 && Song.Markers().Any(m => m.Tick == 0)
        && Song.Markers().All(m => m.Tick % (Song.Bar * 4) == 0 && ArrangementProfile.Sections.Contains(m.Label));
    readonly Dictionary<int, Tone[]> originals = new();
    readonly Dictionary<int, string> originalSounds = new();
    internal bool SoundChanged(int id) => originalSounds.TryGetValue(id, out var v) && v != Mix(id).Instrument && MainWindow.Sounds.Any(s => s.Id == Mix(id).Instrument);
    internal LearnedSection[] Form()
    {
        var markers = Song.Markers().OrderBy(m => m.Tick).ToArray();
        return markers.Select((m, i) => new LearnedSection(m.Label, ((i + 1 < markers.Length ? markers[i + 1].Tick : Song.End) - m.Tick) / Song.Bar)).ToArray();
    }
    internal void ResetArrangementBaseline(IEnumerable<int>? tracks = null)
    {
        if (tracks == null) { originals.Clear(); originalSounds.Clear(); }
        if (!CanArrange) return;
        foreach (var i in tracks ?? Enumerable.Range(1, 11)) { originals[i] = Song.Tracks[i].Notes.ToArray(); originalSounds[i] = Mix(i).Instrument; }
    }
    internal List<ArrangementEdit> ArrangementChanges(string genre)
    {
        List<ArrangementEdit> edits = [];
        if (!CanArrange) return edits;
        var markers = Song.Markers().OrderBy(x => x.Tick).ToArray();
        foreach (var (index, baseline) in originals)
        {
            var before = baseline.ToLookup(n => n.Start / Song.Bar);
            var after = Song.Tracks[index].Notes.ToLookup(n => n.Start / Song.Bar);
            for (int bar = 0; bar < Length; bar++)
            {
                var a = before[bar].ToArray(); var b = after[bar].ToArray();
                if (a.SequenceEqual(b)) continue;
                var mark = markers.Last(x => x.Tick <= bar * Song.Bar);
                var d = new double[20];
                d[0] = Math.Clamp((b.Length - a.Length) / (double)Math.Max(1, a.Length), -1, 4);
                if (a.Length > 0 && b.Length > 0)
                {
                    d[1] = (b.Average(n => n.Velocity) - a.Average(n => n.Velocity)) / 48;
                    d[2] = Math.Clamp(b.Average(n => n.End - n.Start) / a.Average(n => n.End - n.Start) - 1, -1, 1);
                    d[3] = Math.Clamp((b.Average(n => n.Pitch) - a.Average(n => n.Pitch)) / 12, -1, 1);
                }
                foreach (var n in a) d[4 + Math.Min(15, (n.Start % Song.Bar + 60) / 120)]--;
                foreach (var n in b) d[4 + Math.Min(15, (n.Start % Song.Bar + 60) / 120)]++;
                for (int j = 4; j < 20; j++) d[j] = Math.Clamp(d[j], -1, 1);
                if (d.Any(v => Math.Abs(v) > .0001)) edits.Add(new(genre, index, mark.Label, (bar - mark.Tick / Song.Bar) % 4, d));
            }
        }
        return edits;
    }
}

public partial class MainWindow
{
    internal static string ArrangementFile => Path.Combine(UserHome, "arrangement-v1.json");
    Recipe LockedRecipe(Recipe r)
    {
        if (session.Song.Pinned.Count == 0) return r;
        if (!session.CanArrange) throw new InvalidOperationException("Для закрепления верните стандартные 11 партий и секции по 4 такта.");
        return r with { Bars = session.Length, Tempo = session.Song.Bpm };
    }
    internal ArrangementProfile LearnArrangement(string genreId, HashSet<int> ids, int strength, bool form = false)
    {
        var edits = session.ArrangementChanges(genreId).Where(e => ids.Contains(e.Track)).ToList();
        if (edits.Count == 0 && !form && !ids.Any(session.SoundChanged)) throw new InvalidOperationException("Отметьте изменённые партии для обучения.");
        var p = ArrangementProfile.Read(ArrangementFile);
        p = p with { Strength = strength, Examples = p.Examples.Concat(edits).TakeLast(4096).ToList() };
        foreach (int id in ids.Where(session.SoundChanged))
        {
            p.Sounds.RemoveAll(s => s.Genre == genreId && s.Track == id);
            p.Sounds.Add(new(genreId, id, session.Mix(id).Instrument));
        }
        if (form)
        {
            p.Forms.RemoveAll(f => f.Genre == genreId);
            p.Forms.Add(new(genreId, session.Form()));
        }
        p.Save(ArrangementFile);
        session.ResetArrangementBaseline(ids);
        return p;
    }
    internal async Task ArrangementDialog()
    {
        if (job != null) return;
        Stop();
        var song = session.Song;
        var dlg = Popup("Стиль аранжировки", 640);
        var status = Txt("", 13, Muted);
        var stats = Txt("", 13, Mint, true);
        var index = Array.IndexOf(Recipe.Genres, song.HookComposer?.Genre);
        var genres = List(Recipe.Labels, index < 0 ? genre.SelectedIndex : index);
        string Genre() => Recipe.Genres[genres.SelectedIndex];
        var partRows = new StackPanel { Spacing = 3 };
        var selected = new HashSet<int>();
        var strength = new Slider { Maximum = 100, TickFrequency = 1, IsSnapToTickEnabled = true, Value = 80 };
        var percent = Txt("80 %", 14, Mint, true);
        var form = new CheckBox { Content = "Запомнить порядок секций", IsEnabled = session.CanArrange };
        var remember = Btn("Запомнить правки", () => { });
        form.IsCheckedChanged += (_, _) => remember.IsEnabled = selected.Count > 0 || form.IsChecked == true;
        void RefreshList()
        {
            form.IsChecked = false;
            selected.Clear(); partRows.Children.Clear();
            var edits = session.ArrangementChanges(Genre());
            var p = ArrangementProfile.Read(ArrangementFile);
            strength.Value = p.Strength;
            stats.Text = $"Такты · {p.Examples.Count(e => e.Genre == Genre())}   Тембры · {p.Sounds.Count(e => e.Genre == Genre())}   Форма · {(p.Forms.Any(f => f.Genre == Genre()) ? "да" : "нет")}";
            for (int i = 1; i < song.Tracks.Count; i++)
            {
                int id = i;
                var pin = new CheckBox { IsChecked = song.Pinned.Contains(id), IsEnabled = session.CanArrange || song.Pinned.Contains(id), Content = "Закрепить" };
                pin.IsCheckedChanged += (_, _) =>
                {
                    if (pin.IsChecked == true) song.Pinned.Add(id); else song.Pinned.Remove(id);
                    Refresh();
                };
                int changes = edits.Count(e => e.Track == id);
                var use = new CheckBox { Content = "Учесть", IsEnabled = changes > 0 || session.SoundChanged(id) };
                use.IsCheckedChanged += (_, _) => { if (use.IsChecked == true) selected.Add(id); else selected.Remove(id); remember.IsEnabled = selected.Count > 0 || form.IsChecked == true; };
                partRows.Children.Add(PanelBox(Line("*,128,150,104", Txt(Ru(song.Tracks[i].Name), 14, Hue(i), true),
                    Txt(session.SoundChanged(id) ? $"{changes} т. · тембр" : changes == 0 ? "—" : $"{changes} т.", 13, changes == 0 ? Muted : Text), pin, use), new(12, 2)));
            }
            remember.IsEnabled = false;
        }
        void TryRefresh()
        {
            try { RefreshList(); } catch (Exception e) { status.Text = e.Message; }
        }
        strength.ValueChanged += (_, _) => percent.Text = $"{strength.Value:0} %";
        genres.SelectionChanged += (_, _) => TryRefresh();
        status.Text = session.CanArrange ? "Закреплённые партии сохранятся при перестройке. Отметьте «Учесть» для обучения." : "Для обучения нужен проект Bard на 11 партий с секциями по 4 такта.";
        TryRefresh();
        remember.Click += (_, _) =>
        {
            try
            {
                LearnArrangement(Genre(), selected, (int)strength.Value, form.IsChecked == true);
                RefreshList(); status.Text = "Правки записаны. Профиль применяется при следующей генерации.";
            }
            catch (Exception e) { status.Text = e.Message; }
        };
        void SaveStrength()
        {
            var p = ArrangementProfile.Read(ArrangementFile);
            (p with { Strength = (int)strength.Value }).Save(ArrangementFile);
        }
        async void ExportProfile()
        {
            try
            {
                var path = (await dlg.StorageProvider.SaveFilePickerAsync(new() { Title = "Профиль аранжировки", SuggestedFileName = "Bard.bardarr", DefaultExtension = "bardarr", ShowOverwritePrompt = true }))?.TryGetLocalPath();
                if (path == null) return;
                SaveStrength(); ArrangementProfile.Read(ArrangementFile).Save(path);
                status.Text = "Профиль сохранён без MIDI, семплов и файлов плагинов.";
            }
            catch (Exception e) { status.Text = e.Message; }
        }
        async void ImportProfile()
        {
            try
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль аранжировки", AllowMultiple = false, FileTypeFilter = [new("Bard Arrangement") { Patterns = ["*.bardarr"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                var imported = ArrangementProfile.Read(path);
                if (!await Confirm("Заменить профиль всех жанров выбранным файлом?", dlg)) return;
                imported.Save(ArrangementFile); RefreshList(); status.Text = "Профиль подключён.";
            }
            catch (Exception e) { status.Text = e.Message; }
        }
        async void ClearGenre()
        {
            try
            {
                if (!await Confirm("Забыть примеры аранжировки выбранного жанра?", dlg)) return;
                var p = ArrangementProfile.Read(ArrangementFile);
                p.Examples.RemoveAll(e => e.Genre == Genre()); p.Sounds.RemoveAll(e => e.Genre == Genre()); p.Forms.RemoveAll(e => e.Genre == Genre()); p.Save(ArrangementFile); RefreshList();
                status.Text = "Примеры жанра удалены.";
            }
            catch (Exception e) { status.Text = e.Message; }
        }
        void Finish(bool rebuild)
        {
            try
            {
                SaveStrength();
                if (rebuild && song.Pinned.Count == song.Tracks.Count - 1) { status.Text = "Открепите хотя бы одну партию."; return; }
                dlg.Close(rebuild);
            }
            catch (Exception e) { status.Text = e.Message; }
        }
        var rebuild = Btn("Перестроить", () => Finish(true), "primary");
        rebuild.IsEnabled = session.CanArrange;
        dlg.Content = PanelBox(Stack("48,42,32,*,46,44,34,48",
            Line("*,165", Txt("Стиль аранжировки", 23, Text, true), genres),
            Line("*,100,210,48", stats, Txt("Влияние", 13, Muted), strength, percent),
            Line("*,128,150,115", Txt("Партия", 13, Muted), Txt("Изменено", 13, Muted), Txt("При генерации", 13, Muted), Txt("Обучение", 13, Muted)),
            new ScrollViewer { Content = partRows },
            Row(form, Btn("Экспорт", ExportProfile), Btn("Импорт", ImportProfile), Btn("Забыть жанр", ClearGenre, "plain")),
            Txt("Сравнение с открытием проекта или последним обучением. Влияние 0 % отключает профиль.", 13, Muted),
            status, Line("Auto,*,Auto,Auto", remember, new Border(), Btn("Готово", () => Finish(false)), rebuild)), new(22), Bg);
        if (await dlg.ShowDialog<bool>(this))
        {
            try
            {
                var r = Read();
                var h = song.HookComposer;
                var m = Array.IndexOf(Recipe.Modes, h?.Scale);
                await Generate(rebuild: r with
                {
                    Genre = genres.SelectedIndex,
                    Tempo = song.Bpm,
                    Bars = session.Length,
                    Seed = Random.Shared.Next(1, 99999999),
                    Key = h?.Tonic is >= 0 and <= 11 ? h.Tonic.Value : r.Key,
                    Mode = m >= 0 ? m : r.Mode
                });
            }
            catch (Exception e) { Message(e.Message); }
        }
    }
}
