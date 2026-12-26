using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

internal record EncodedStyle(int Version, double[] Code, bool[] Mask, double[] Energy);
internal record StyleData(int Version, int Files, int Notes, int Bars, int[] Intervals, int[] Roots, int[] Moves, int[][] Groove, int[] Active, EncodedStyle? Encoder = null)
{
    public bool Valid => (Encoder == null || Encoder is { Version: 1, Code.Length: 12, Mask.Length: 20, Energy.Length: 8 } && Encoder.Code.Concat(Encoder.Energy).All(x => Math.Abs(x) <= 1)) && Version == 1 && Files is > 0 and <= 64 && Notes > 0 && Bars > 0 &&
        Intervals is { Length: 25 } && Roots is { Length: 12 } && Moves is { Length: 12 } && Active is { Length: 8 } &&
        Groove is { Length: 8 } && Groove.All(x => x is { Length: 16 }) &&
        Intervals.Concat(Roots).Concat(Moves).Concat(Active).Concat(Groove.SelectMany(x => x)).All(x => x >= 0);
    public static async Task<StyleData> Analyze(string[] paths, CancellationToken ct)
    {
        string temp = Path.Combine(Path.GetTempPath(), "bard-" + Guid.NewGuid());
        try
        {
            File.WriteAllText(temp + ".json", JsonSerializer.Serialize(paths));
            await Backend.Run(["-m", "bard.personal", temp + ".json", temp + ".out"], ct);
            var data = JsonSerializer.Deserialize<StyleData>(File.ReadAllText(temp + ".out"), Taste.Options);
            return data?.Valid == true ? data : throw new InvalidDataException("Неверный формат профиля.");
        }
        finally { File.Delete(temp + ".json"); File.Delete(temp + ".out"); }
    }
}
internal record PersonalStyle(string Name, StyleData Data, int Melody, int Harmony, int Rhythm, int Phrase = 0, int Interaction = 0, int Climax = 0);
internal record StyleLibrary(List<PersonalStyle> Items, int Active)
{
    [System.Text.Json.Serialization.JsonIgnore]
    public PersonalStyle? Current => Active < 0 ? null : Items[Active];
    public static StyleLibrary Load(string file)
    {
        if (!File.Exists(file)) return new([], -1);
        var lib = JsonSerializer.Deserialize<StyleLibrary>(File.ReadAllText(file), Taste.Options);
        if (lib?.Items == null || lib.Active < -1 || lib.Active >= lib.Items.Count ||
            lib.Items.Any(s => s?.Data?.Valid != true || string.IsNullOrWhiteSpace(s.Name) || s.Melody is < 0 or > 100 || s.Harmony is < 0 or > 100 || s.Rhythm is < 0 or > 100 || s.Phrase is < 0 or > 100 || s.Interaction is < 0 or > 100 || s.Climax is < 0 or > 100))
            throw new InvalidDataException("Не удалось проверить библиотеку.");
        return lib;
    }
    public void Save(string file)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        var temp = file + Guid.NewGuid() + ".tmp";
        try { File.WriteAllText(temp, JsonSerializer.Serialize(this, Taste.Options)); File.Move(temp, file, true); }
        finally { File.Delete(temp); }
    }
}
public partial class MainWindow
{
    internal readonly string styleFile = Environment.GetCommandLineArgs().Contains("--check") ?
        Path.Combine(Backend.Root, "runs", "studio-check", "profile-" + Guid.NewGuid() + ".json") :
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Bard Studio", "styles-v1.json");
    internal StyleLibrary styles = new([], -1);
    readonly Button styleButton = new() { HorizontalAlignment = HorizontalAlignment.Stretch };
    internal StyleEditor? Editor;
    void InitStyle()
    {
        try { styles = StyleLibrary.Load(styleFile); }
        catch (Exception) { styleButton.Content = "Ошибка профилей"; ToolTip.SetTip(styleButton, "Проверьте файл " + styleFile); return; }
        StyleCaption();
        styleButton.Click += async (_, _) => await EditStyle();
    }
    void StyleCaption()
    {
        var label = styles.Current?.Name ?? "Настроить";
        styleButton.Content = Txt(styles.Current == null ? "Мой стиль  ›" : "Стиль · " + label, 13, Mint, true);
        styleButton.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        ToolTip.SetTip(styleButton, "Профили по собственным MIDI · " + label);
    }
    internal async Task EditStyle()
    {
        if (job != null || Editor != null) return;
        Stop();
        Editor = new StyleEditor(styles, styleFile);
        try
        {
            if (await Editor.ShowDialog<StyleLibrary?>(this) is { } updated)
            {
                styles = updated; StyleCaption();
                Message(styles.Current == null ? "Персональный стиль отключён." : "Для новых треков выбран стиль «" + styles.Current.Name + "».");
            }
        }
        finally { Editor = null; }
    }
    async Task CreateTrack(Recipe r, string path, CancellationToken ct, params string[] extra)
    {
        await CreateUnmixed(r, path, ct, extra);
        if (!File.Exists(ProductionFile)) return;
        var profile = ProductionProfile.Read(ProductionFile);
        if (profile.Strength == 0 || !profile.Styles.ContainsKey(Recipe.Genres[r.Genre])) return;
        foreach (var folder in extra.Contains("--director") ? Enumerable.Range(1, 3).Select(i => Path.Combine(path, $"rank-{i}")) : new[] { path })
        {
            ct.ThrowIfCancellationRequested();
            var file = Path.Combine(folder, "track.bard");
            var song = Song.Load(file);
            profile.Apply(song, r.Genre);
            song.Save(file);
        }
    }
    async Task CreateUnmixed(Recipe r, string path, CancellationToken ct, string[] extra)
    {
        if (session.Song.Pinned.Count == 0)
        {
            await GenerateFiles(r, path, ct, extra);
            return;
        }
        if (extra.Contains("--chosen-hook") && session.Song.Pinned.Any(i => session.Song.Tracks[i].Role == "lead"))
            throw new InvalidOperationException("Открепите мелодию перед выбором нового мотива.");
        var pins = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".bard");
        try
        {
            session.Song.Save(pins);
            await GenerateFiles(r, path, ct, [.. extra, "--pins", pins]);
        }
        finally { File.Delete(pins); }
    }
    async Task GenerateFiles(Recipe r, string path, CancellationToken ct, string[] extra)
    {
        extra = ComposerArguments(extra);
        var style = styles.Current;
        if (style == null) { await Backend.Run([.. GenerationArgs(r, path), .. extra], ct); return; }
        var temp = Path.Combine(Path.GetTempPath(), "bard-" + Guid.NewGuid() + ".json");
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(style.Data, Taste.Options));
            await Backend.Run([.. GenerationArgs(r, path), "--personal", temp, "--influence", style.Melody.ToString(), style.Harmony.ToString(), style.Rhythm.ToString(), "--expression", style.Phrase.ToString(), style.Interaction.ToString(), style.Climax.ToString(), .. extra], ct);
        }
        finally { File.Delete(temp); }
    }

    internal sealed class StyleEditor : Window
    {
        readonly string file;
        readonly List<PersonalStyle> items;
        readonly ComboBox picker = new();
        readonly TextBox title = new() { MaxLength = 38, PlaceholderText = "Название профиля" };
        readonly TextBlock info = Txt("", 13, Muted), notice = Txt("", 12, Muted);
        readonly Slider[] levels = [new(), new(), new(), new(), new(), new()];
        readonly StackPanel detail = new() { Spacing = 9 };
        readonly Button remove, save, import;
        readonly CancellationTokenSource cancel = new();
        bool updating;
        public StyleEditor(StyleLibrary lib, string path)
        {
            file = path; items = [.. lib.Items];
            Title = "Bard Studio · Мой стиль";
            Width = 810; Height = 638; MinWidth = 740; MinHeight = 556;
            Background = Ink(Bg); WindowStartupLocation = WindowStartupLocation.CenterOwner;
            var header = Line("*,Auto", Txt("Мой стиль", 23, Text, true), Txt("Style Encoder    /    CPU", 12, Mint));
            import = Btn("Добавить MIDI", async () => await PickSources(), "primary");
            remove = Btn("Удалить", Remove);
            save = Btn("Сохранить", Commit, "primary");
            var basic = new StackPanel(); var neural = new StackPanel();
            var settings = Line("*,24,*", basic, new Border(), neural);
            basic.Children.Add(Txt("Музыкальные признаки", 13, Muted, true));
            neural.Children.Add(Txt("Style Encoder", 13, Mint, true));
            string[] labels = ["Мелодия", "Гармония", "Ритм", "Развитие фраз", "Связь партий", "Кульминации"];
            for (int i = 0; i < levels.Length; i++)
            {
                int k = i;
                var slider = levels[i]; slider.Height = 42; slider.Maximum = 100; slider.TickFrequency = 1; slider.IsSnapToTickEnabled = true;
                var amount = Txt("0%", 13, Accent, true);
                slider.ValueChanged += (_, _) => { amount.Text = $"{slider.Value:0}%"; if (!updating) Store(k, (int)slider.Value); };
                (k < 3 ? basic : neural).Children.Add(Line("115,*,44", Txt(labels[i], 14, Text, true), slider, amount));
            }
            title.LostFocus += (_, _) => { if (Index >= 0 && title.Text != null) { int i = Index; items[i] = items[i] with { Name = title.Text.Trim() }; if (picker.SelectedItem?.ToString() != items[i].Name) Select(i); } };
            picker.SelectionChanged += (_, _) => { if (!updating) Display(); };
            title.TextChanged += (_, _) => { if (!updating && Index >= 0) items[Index] = items[Index] with { Name = title.Text ?? "" }; };
            Content = PanelBox(Stack("46,50,44,34,*,154,50", header, Line("*,Auto,Auto", picker, import, remove),
                Line("115,*", Txt("Название", 13, Muted), title), info, new ScrollViewer { Content = detail }, settings,
                Line("*,Auto,Auto", notice, Btn("Отмена", () => Close(), "plain"), save)), new(24, 12), Bg);
            Closed += (_, _) => cancel.Cancel();
            Select(lib.Active);
        }
        int Index => picker.SelectedIndex - 1;
        void Store(int k, int value)
        {
            if (Index < 0) return;
            var item = items[Index];
            items[Index] = k switch { 0 => item with { Melody = value }, 1 => item with { Harmony = value }, 2 => item with { Rhythm = value }, 3 => item with { Phrase = value }, 4 => item with { Interaction = value }, _ => item with { Climax = value } };
        }
        void Select(int index)
        {
            updating = true; picker.ItemsSource = new[] { "Без персонального стиля" }.Concat(items.Select(x => x.Name)).ToArray();
            picker.SelectedIndex = index + 1; updating = false; Display();
        }
        void Display()
        {
            updating = true;
            detail.Children.Clear();
            remove.Content = "Удалить"; title.IsEnabled = remove.IsEnabled = Index >= 0;
            foreach (var s in levels) { s.IsEnabled = Index >= 0; s.Value = 0; }
            notice.Text = "Влияние на новые треки. 0% отключает параметр.";
            if (Index < 0)
            {
                title.Text = "";
                info.Text = "Выберите один или несколько своих проектов MIDI или Bard.";
                detail.Children.Add(Txt("1    Нажмите «Добавить MIDI» и выберите до 64 файлов в размере 4/4.", 14, Text));
                detail.Children.Add(Txt("2    Задайте название и силу влияния каждого признака.", 14, Text));
                detail.Children.Add(Txt("3    Сохраните профиль и нажмите «Создать трек» в генераторе.", 14, Text));
                detail.Children.Add(Txt("Сохраняются статистика и вектор стиля. Исходники не копируются.", 12, Mint));
            }
            else
            {
                var item = items[Index]; var d = item.Data;
                title.Text = item.Name;
                info.Text = $"Проектов   {d.Files}       Тактов   {d.Bars}       Нот   {d.Notes}       Интервалов   {d.Intervals.Sum()}";
                var count = d.Intervals.Sum();
                string melodic = count == 0 ? "Недостаточно мелодических нот" : $"Повторы   {100.0 * d.Intervals[12] / count:0}%     ·     Ходы на 1–2 полутона   {100.0 * (d.Intervals[10] + d.Intervals[11] + d.Intervals[13] + d.Intervals[14]) / count:0}%";
                string harmonic = d.Roots.Sum() == 0 ? "Трезвучия не определены" : $"Тактов с трезвучиями   {d.Roots.Sum()}     ·     Смены аккордов   {d.Moves.Sum()}";
                detail.Children.Add(Line("115,*", Txt("Интервалы", 13, Mint), Txt(melodic)));
                detail.Children.Add(Line("115,*", Txt("Аккорды", 13, Mint), Txt(harmonic)));
                var hits = Enumerable.Range(0, 16).Select(j => d.Groove.Sum(x => x[j])).ToArray();
                var meter = new Grid { ColumnDefinitions = new(string.Join(",", Enumerable.Repeat("*", 16))), ColumnSpacing = 5, Height = 54 };
                for (int j = 0; j < 16; j++)
                {
                    var bar = new Border { CornerRadius = new(2), Background = Ink(j % 4 == 0 ? Accent : Mint), Height = 2 + 51.0 * hits[j] / Math.Max(1, hits.Max()), VerticalAlignment = VerticalAlignment.Bottom };
                    ToolTip.SetTip(bar, $"Шаг {j + 1} · {hits[j]}"); Grid.SetColumn(bar, j); meter.Children.Add(bar);
                }
                detail.Children.Add(Line("115,*", Txt("Сетка 1/16", 13, Mint), meter));
                detail.Children.Add(Txt("Высота столбца показывает частоту атак. Оранжевым отмечены начала долей.", 12, Muted));
                for (int i = 3; i < 6; i++) levels[i].IsEnabled = false;
                if (d.Encoder is { } enc)
                {
                    levels[3].Value = item.Phrase; levels[4].Value = item.Interaction; levels[5].Value = item.Climax;
                    levels[3].IsEnabled = enc.Mask.Take(10).Any(x => x);
                    levels[4].IsEnabled = enc.Mask[10] || enc.Mask[11];
                    levels[5].IsEnabled = enc.Mask[12];
                    if (enc.Mask[12])
                    {
                        var curve = new Grid { ColumnDefinitions = new("*,*,*,*,*,*,*,*"), ColumnSpacing = 5, Height = 44 };
                        for (int j = 0; j < 8; j++)
                        {
                            var bar = new Border { CornerRadius = new(2), Height = 4 + 19 * (1 + enc.Energy[j]), VerticalAlignment = VerticalAlignment.Bottom, Background = Ink(enc.Energy[j] == enc.Energy.Max() ? Accent : Mint) };
                            ToolTip.SetTip(bar, $"Часть {j + 1} из 8 · относительная активность {enc.Energy[j]:+0.00;-0.00;0}");
                            Grid.SetColumn(bar, j); curve.Children.Add(bar);
                        }
                        detail.Children.Add(Line("115,*", Txt("Динамика", 13, Mint), curve));
                    }
                    else detail.Children.Add(Txt("Для оценки кульминаций нужен проект длиной от восьми тактов.", 12, Muted));
                }
                else detail.Children.Add(Txt("Для Style Encoder добавьте MIDI заново. Нужны фразы от четырёх тактов.", 12, Accent));
                levels[0].Value = item.Melody; levels[1].Value = item.Harmony; levels[2].Value = item.Rhythm;
                levels[0].IsEnabled = count > 0; levels[1].IsEnabled = d.Roots.Sum() > 0;
            }
            updating = false;
        }
        async Task PickSources()
        {
            try
            {
                var files = await StorageProvider.OpenFilePickerAsync(new() { AllowMultiple = true, Title = "Проекты для одного профиля", FileTypeFilter = [new("MIDI / Bard") { Patterns = ["*.mid", "*.midi", "*.bard"] }] });
                if (files.Count > 0) await Analyze(files.Select(f => f.TryGetLocalPath() ?? throw new IOException("Нужны локальные файлы.")).ToArray());
            }
            catch (Exception ex) { Warn(ex.Message); }
        }
        void Warn(string text) { notice.Text = text; ToolTip.SetTip(notice, text); }
        internal async Task Analyze(string[] paths)
        {
            import.IsEnabled = save.IsEnabled = picker.IsEnabled = remove.IsEnabled = false;
            notice.Text = "Анализирую проекты…";
            try
            {
                var data = await StyleData.Analyze(paths, cancel.Token);
                if (cancel.IsCancellationRequested) return;
                int n = items.Count + 1;
                while (items.Any(x => x.Name == "Стиль " + n)) n++;
                items.Add(new("Стиль " + n, data, data.Intervals.Sum() > 0 ? 70 : 0, data.Roots.Sum() > 0 ? 70 : 0, 70,
                data.Encoder?.Mask.Take(10).Any(x => x) == true ? 70 : 0,
                data.Encoder?.Mask.Skip(10).Take(2).Any(x => x) == true ? 70 : 0,
                data.Encoder?.Mask[12] == true ? 70 : 0));
                Select(items.Count - 1);
            }
            catch (OperationCanceledException) { }
            catch (Exception ex) { Warn(ex.Message.Replace("ValueError: ", "")); }
            finally { import.IsEnabled = save.IsEnabled = picker.IsEnabled = true; remove.IsEnabled = Index >= 0; }
        }
        void Remove()
        {
            if (Index < 0) return;
            if (remove.Content?.ToString() != "Подтвердить") { remove.Content = "Подтвердить"; return; }
            items.RemoveAt(Index); Select(-1);
        }
        internal void Commit()
        {
            try
            {
                if (Index >= 0) items[Index] = items[Index] with { Name = title.Text?.Trim() ?? "" };
                if (items.Any(p => string.IsNullOrWhiteSpace(p.Name)) || items.Select(x => x.Name.Trim()).Distinct(StringComparer.OrdinalIgnoreCase).Count() != items.Count)
                {
                    Warn("Каждому профилю нужно уникальное название."); return;
                }
                var next = new StyleLibrary(items, Index);
                next.Save(file); Close(next);
            }
            catch (Exception ex) { Warn(ex.Message); }
        }
    }
}
