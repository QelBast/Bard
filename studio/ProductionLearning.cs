using System.Text.Json;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

// Each output has independent evidence. A pan edit must never teach a default EQ.
internal sealed class ChannelStyle
{
    internal static readonly string[] Names = ["Громк.", "Пан.", "Эхо", "Низ", "Сер.", "Верх", "Компр."];
    static readonly int[] Min = [0, -100, 0, -12, -12, -12, 0], Max = [120, 100, 100, 12, 12, 12, 100];
    internal static int[] Values(ChannelMix m) => [m.Level, m.Pan, m.Echo, m.Low, m.Mid, m.High, m.Compression];
    public double[][] Weights { get; init; } = Enumerable.Range(0, 7).Select(_ => new double[6]).ToArray();
    public int[] Seen { get; init; } = new int[7];
    internal bool Valid => Seen is { Length: 7 } && Seen.All(n => n is >= 0 and <= 1000000)
        && Weights is { Length: 7 } && Weights.All(w => w is { Length: 6 } && w.All(x => double.IsFinite(x) && Math.Abs(x) <= 8));

    // Fixed tanh hidden units with a normalized online delta rule for the readout.
    static double[] Hidden(Song song, int i)
    {
        var notes = song.Tracks[i].Notes;
        double density = notes.Count / (double)Math.Max(1, song.End / song.Bar) / 6 - 1;
        double velocity = notes.Count == 0 ? 0 : notes.Average(n => n.Velocity) / 64 - 1;
        double sustain = notes.Count == 0 ? 0 : notes.Average(n => n.End - n.Start) / 480 - 1;
        double bpm = (song.Bpm - 130) / 50d;
        return [1, .4 * Math.Tanh(velocity + density), .4 * Math.Tanh(sustain - density), .4 * Math.Tanh(bpm), .4 * Math.Tanh(velocity - sustain), .4 * Math.Tanh(bpm + density)];
    }
    static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int j = 0; j < a.Length; j++) sum += a[j] * b[j];
        return sum;
    }
    internal void Train(Song song, int i, int[] baseline)
    {
        var h = Hidden(song, i);
        var target = Values(song.StudioMix.GetValueOrDefault(i) ?? new());
        for (int j = 0; j < 7; j++)
        {
            if (target[j] == baseline[j]) continue;
            var w = Weights[j];
            double y = (target[j] - Min[j]) / (double)(Max[j] - Min[j]);
            double step = (Seen[j] == 0 ? 1 : .25) * (y - Dot(h, w)) / Dot(h, h);
            for (int k = 0; k < h.Length; k++) w[k] = Math.Clamp(w[k] + step * h[k], -8, 8);
            Seen[j] = Math.Min(1000000, Seen[j] + 1);
        }
    }
    internal ChannelMix Predict(Song song, int i, ChannelMix m, int strength)
    {
        var h = Hidden(song, i);
        var v = Values(m);
        for (int j = 0; j < 7; j++)
        {
            if (Seen[j] == 0) continue;
            double y = Min[j] + Math.Clamp(Dot(h, Weights[j]), 0, 1) * (Max[j] - Min[j]);
            v[j] = (int)Math.Round(v[j] + (y - v[j]) * strength / 100);
        }
        return m with { Level = v[0], Pan = v[1], Echo = v[2], Low = v[3], Mid = v[4], High = v[5], Compression = v[6] };
    }
}

internal record ProductionProfile(int Version, int Strength, Dictionary<string, Dictionary<int, ChannelStyle>> Styles)
{
    public static ProductionProfile Read(string file)
    {
        if (!File.Exists(file)) return new(1, 80, new());
        if (new FileInfo(file).Length > 256000) throw new InvalidDataException("Слишком большой профиль сведения.");
        var p = JsonSerializer.Deserialize<ProductionProfile>(File.ReadAllText(file), Taste.Options);
        if (p is not { Version: 1, Strength: >= 0 and <= 100, Styles: not null } ||
            p.Styles.Any(x => !Recipe.Genres.Contains(x.Key) || x.Value == null || x.Value.Any(y => y.Key is < 1 or > 11 || y.Value?.Valid != true)))
            throw new InvalidDataException("Проверьте профиль сведения.");
        return p;
    }
    public void Save(string file)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        var temp = file + Guid.NewGuid() + ".tmp";
        try { File.WriteAllText(temp, JsonSerializer.Serialize(this, Taste.Options)); File.Move(temp, file, true); }
        finally { File.Delete(temp); }
    }
    internal void Apply(Song song, int genre)
    {
        if (Strength == 0 || !Styles.TryGetValue(Recipe.Genres[genre], out var group)) return;
        foreach (var (i, style) in group)
        {
            if (i >= song.Tracks.Count || song.Pinned.Contains(i) || song.Tracks[i].Name != StudioSession.Standard[i - 1]) continue;
            song.StudioMix[i] = style.Predict(song, i, song.StudioMix.GetValueOrDefault(i) ?? new(), Strength);
        }
    }
}
public partial class StudioSession
{
    readonly Dictionary<int, int[]> mixBaseline = new();
    internal void ResetMixBaseline()
    {
        mixBaseline.Clear();
        for (int i = 1; i < Song.Tracks.Count; i++) mixBaseline[i] = ChannelStyle.Values(Mix(i));
    }
    internal IEnumerable<int> MixChanges(int i)
    {
        if (!mixBaseline.TryGetValue(i, out var old)) yield break;
        var v = ChannelStyle.Values(Mix(i));
        for (int k = 0; k < v.Length; k++) if (v[k] != old[k]) yield return k;
    }
    internal bool StandardMix => Song.Tracks.Skip(1).Select(t => t.Name).SequenceEqual(Standard);
    internal void LearnMix(ProductionProfile p, int genre, HashSet<int> ids, string file)
    {
        var tracks = ids.Where(i => MixChanges(i).Any()).ToArray();
        if (!StandardMix || tracks.Length == 0) throw new InvalidOperationException("Выберите изменённые партии стандартного проекта Bard.");
        var key = Recipe.Genres[genre];
        if (!p.Styles.TryGetValue(key, out var group)) p.Styles[key] = group = new();
        foreach (var i in tracks)
        {
            if (!group.TryGetValue(i, out var model)) group[i] = model = new();
            model.Train(Song, i, mixBaseline[i]);
        }
        p.Save(file);
        foreach (var i in tracks) mixBaseline[i] = ChannelStyle.Values(Mix(i));
    }
}

public partial class MainWindow
{
    internal static string ProductionFile => Path.Combine(UserHome, "production-v1.json");
    internal async Task ProductionDialog()
    {
        if (job != null) return;
        Stop();
        var dlg = Popup("Стиль сведения", 640);
        var index = Array.IndexOf(Recipe.Genres, session.Song.HookComposer?.Genre);
        var genres = List(Recipe.Labels, index < 0 ? genre.SelectedIndex : index);
        var rows = new StackPanel { Spacing = 2 };
        var status = Txt("", 13, Muted);
        var stats = Txt("", 13, Mint, true);
        var percent = Txt("", 14, Mint, true);
        var slider = Fader(0, 100, 80);
        var selected = new HashSet<int>();
        var learn = Btn("Запомнить", () => { }, "primary");
        ProductionProfile ReadProfile() => ProductionProfile.Read(ProductionFile) with { Strength = (int)slider.Value };
        string Key() => Recipe.Genres[genres.SelectedIndex];
        void RefreshRows()
        {
            selected.Clear(); rows.Children.Clear(); learn.IsEnabled = false;
            var group = ReadProfile().Styles.GetValueOrDefault(Key());
            stats.Text = $"Партий в профиле   {group?.Count ?? 0} / 11";
            if (!session.StandardMix) { status.Text = "Для обучения нужен стандартный проект Bard на 11 партий."; return; }
            for (int i = 1; i <= 11; i++)
            {
                var id = i;
                var v = ChannelStyle.Values(session.Mix(i));
                var changes = session.MixChanges(i).ToArray();
                var check = new CheckBox { Content = "Учесть", IsEnabled = changes.Length > 0 };
                check.IsCheckedChanged += (_, _) => { if (check.IsChecked == true) selected.Add(id); else selected.Remove(id); learn.IsEnabled = selected.Count > 0; };
                var cells = Enumerable.Range(0, 7).Select(j => Txt(v[j].ToString(), 13, changes.Contains(j) ? Mint : Muted, changes.Contains(j))).ToArray();
                rows.Children.Add(Line("154,60,54,52,50,50,55,68,*", Txt(Ru(session.Song.Tracks[i].Name), 13, Hue(i), true), cells[0], cells[1], cells[2], cells[3], cells[4], cells[5], cells[6], check));
            }
        }
        void Try(Action action) { try { action(); } catch (Exception e) { status.Text = e.Message; } }
        slider.ValueChanged += (_, _) => percent.Text = $"{slider.Value:0} %";
        Try(() => slider.Value = ProductionProfile.Read(ProductionFile).Strength);
        percent.Text = $"{slider.Value:0} %";
        genres.SelectionChanged += (_, _) => Try(RefreshRows);
        learn.Click += (_, _) => Try(() => { session.LearnMix(ReadProfile(), genres.SelectedIndex, selected, ProductionFile); RefreshRows(); status.Text = "Правки сохранены для новых проектов. Текущий микс остался прежним."; });
        Try(RefreshRows);
        async void Forget()
        {
            if (!await Confirm("Забыть настройки сведения выбранного жанра?", dlg)) return;
            Try(() => { var p = ReadProfile(); p.Styles.Remove(Key()); p.Save(ProductionFile); RefreshRows(); status.Text = "Профиль жанра сброшен."; });
        }
        async void Export()
        {
            try
            {
                var file = (await dlg.StorageProvider.SaveFilePickerAsync(new() { Title = "Профиль сведения", SuggestedFileName = "Mix.bardmix", DefaultExtension = "bardmix", ShowOverwritePrompt = true }))?.TryGetLocalPath();
                if (file == null) return;
                ReadProfile().Save(file); status.Text = "Профиль всех жанров сохранён без аудио и плагинов.";
            }
            catch (Exception e) { status.Text = e.Message; }
        }
        async void Import()
        {
            try
            {
                var file = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль сведения", AllowMultiple = false, FileTypeFilter = [new("Bard Mix") { Patterns = ["*.bardmix"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (file == null || !File.Exists(file)) return;
                var profile = ProductionProfile.Read(file);
                if (!await Confirm("Заменить профиль сведения для всех жанров?", dlg)) return;
                profile.Save(ProductionFile); slider.Value = profile.Strength; RefreshRows(); status.Text = "Профиль загружен для следующих генераций.";
            }
            catch (Exception e) { status.Text = e.Message; }
        }
        dlg.Content = PanelBox(Stack("48,44,38,30,*,34,34,48",
            Line("*,175", Txt("Стиль сведения", 23, Text, true), genres),
            Line("*,90,215,52", stats, Txt("Влияние", 13, Muted), slider, percent),
            Txt("Цветом отмечены изменения с открытия проекта или последнего обучения партии.", 13, Muted),
            Line("154,60,54,52,50,50,55,68,*", Txt("Партия", 12, Muted), Txt("Громк.", 12, Muted), Txt("Пан.", 12, Muted), Txt("Эхо", 12, Muted), Txt("Низ", 12, Muted), Txt("Сер.", 12, Muted), Txt("Верх", 12, Muted), Txt("Компр.", 12, Muted), Txt("Обучение", 12, Muted)),
            new ScrollViewer { Content = rows },
            Txt("0 % отключает профиль. Закреплённые партии при перестройке сохраняют свой микс.", 13, Muted),
            status, Line("Auto,Auto,Auto,*,Auto,Auto", Btn("Экспорт", Export), Btn("Импорт", Import), Btn("Забыть жанр", Forget, "plain"), new Border(), Btn("Готово", () => Try(() => { ReadProfile().Save(ProductionFile); dlg.Close(); })), learn)), new(22), Bg);
        await dlg.ShowDialog(this);
    }
}
