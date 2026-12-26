using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow
{
    internal sealed record RefInput(string File, int Weight, string Role = "all");
    internal sealed record AudioInfo(int? Bpm, int? Tonic, string? Mode, string? Key, string[]? Chords, bool Form, bool GlobalMix);
    bool refHarmony;
    static readonly string[] Roles32 = ["all", "bass", "drums", "pad", "form", "harmony"];
    internal record StemInfo(double[] Drums, double[] Bass, double Activity, double[][] Transitions);
    internal record GrooveInfo(double[][] Lanes, double Together, int Bars, double Swing);
    internal record RefResult(int Files, int Sources, double[] Energy, double[][] Sections, double[] Target, AudioInfo? Audio32, StemInfo? Stem33, GrooveInfo? Groove34);
    internal List<RefInput> refInputs = [];
    internal Window? RefWindow;
    internal Button? RefAnalyze, RefUse;
    internal Task? RefTask;
    internal string? refPath;
    readonly Button refButton = Btn("Референсы", () => { }, "plain");
    int refGroove = 70; bool refStems;
    int refSound = 70, refForm = 75;
    string[] ReferenceArgs() => refPath == null ? [] : ["--reference31", refPath, "--ref-form", refForm.ToString(), "--ref-sound", refSound.ToString(), "--ref-groove", refStems ? refGroove.ToString() : "0", .. (refHarmony ? new[] { "--ref-harmony" } : Array.Empty<string>())];
    void ClearReference()
    {
        if (refPath != null)
        {
            if (profile30 == refPath) profile30 = null;
            try { File.Delete(refPath); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
        refPath = null; refHarmony = false; refInputs = []; refButton.Content = "Референсы";
    }
    internal async Task References()
    {
        if (RefWindow != null || job != null) return;
        Stop();
        var dialog = RefWindow = new Window { Title = "Аудиореференсы", Width = 890, Height = 746, MinWidth = 790, MinHeight = 656, Background = Ink(Bg), WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var folder = Directory.CreateTempSubdirectory("BardRef-").FullName;
        var request = Path.Combine(folder, "input.json");
        var output = Path.Combine(folder, "result.bardref");
        var items = refInputs.ToList();
        var inputs = new StackPanel { Spacing = 5 };
        var graph = new Grid { ColumnSpacing = 3, Height = 88 };
        var status = Txt("", 13, Muted);
        var summary = Txt("Энергия по ходу трека", 15, Text, true);
        var map = Txt("", 13, Mint, true);
        var mix = Txt("", 13, Muted);
        AudioInfo? detected = null;
        var detail = Txt("", 15, Mint, true);
        var syncTempo = new CheckBox { Content = "Взять BPM" };
        var syncKey = new CheckBox { Content = "Взять тональность" };
        var useHarmony = new CheckBox { Content = "Учитывать аккорды", IsChecked = refHarmony };
        var controls = new StackPanel { Spacing = 3 };
        CancellationTokenSource? running = null;
        var use = RefUse = Btn("Использовать", () => dialog.Close(true), "primary");
        var save = Btn("Экспорт", async () =>
        {
            try
            {
                var path = (await dialog.StorageProvider.SaveFilePickerAsync(new() { Title = "Профиль референсов", SuggestedFileName = "Reference.bardref", DefaultExtension = "bardref", ShowOverwritePrompt = true, FileTypeChoices = [new("Bard Reference") { Patterns = ["*.bardref"] }] }))?.TryGetLocalPath();
                if (path == null) return;
                if (!path.EndsWith(".bardref", StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("Выберите расширение .bardref");
                File.Copy(output, path, true); status.Text = "Профиль сохранён.";
            }
            catch (Exception e) { status.Text = e.Message; }
        });
        Slider Influence(string name, int value)
        {
            var slider = new Slider { Minimum = 0, Maximum = 100, TickFrequency = 1, IsSnapToTickEnabled = true, Value = value, Height = 39 };
            var label = Txt($"{value} %", 14, Mint, true);
            slider.ValueChanged += (_, _) => label.Text = $"{slider.Value:0} %";
            controls.Children.Add(Line("155,*,65", Txt(name, 14), slider, label));
            return slider;
        }
        var sound = Influence("Звучание", refSound);
        var form = Influence("Структура", refForm);
        var groove = Influence("Ритм и бас", refGroove);
        var rhythm = controls.Children.Last();
        var strips = new StackPanel { Spacing = 4 };
        var band = new Grid();
        band.Children.Add(mix); band.Children.Add(strips);
        Grid Steps(string label, double[] values, string color)
        {
            var bars = new Grid { ColumnSpacing = 4 };
            for (int i = 0; i < 16; i++)
            {
                bars.ColumnDefinitions.Add(new ColumnDefinition(GridLength.Star));
                var step = new Border { Background = Ink(color), Height = 13, Opacity = .11 + .89 * values[i], CornerRadius = new CornerRadius(2), Margin = new Thickness(i % 4 == 0 ? 6 : 0, 0, 0, 0) };
                ToolTip.SetTip(step, $"{i + 1}/16  ·  {values[i]:P0}"); Grid.SetColumn(step, i); bars.Children.Add(step);
            }
            return Line("140,*", Txt(label, 12, Muted), bars);
        }
        void Invalidate()
        {
            use.IsEnabled = save.IsEnabled = false;
            rhythm.IsVisible = strips.IsVisible = false; mix.IsVisible = true; strips.Children.Clear();
            detected = null; detail.Text = ""; syncTempo.IsEnabled = syncKey.IsEnabled = useHarmony.IsEnabled = false; graph.Children.Clear(); map.Text = ""; mix.Text = "";
            summary.Text = "Энергия по ходу трека";
            status.Text = items.Count == 0 ? "Добавьте свои WAV или профили Trainer." : "Нажмите «Анализировать», чтобы пересчитать смесь.";
        }
        void Draw()
        {
            inputs.Children.Clear();
            for (int j = 0; j < items.Count; j++)
            {
                int index = j;
                var item = items[index];
                var slider = new Slider { Minimum = 0, Maximum = 100, TickFrequency = 1, IsSnapToTickEnabled = true, Value = item.Weight, Height = 37 };
                var label = Txt(item.Weight.ToString(), 14, Mint, true);
                slider.ValueChanged += (_, _) => { items[index] = items[index] with { Weight = (int)Math.Round(slider.Value) }; label.Text = items[index].Weight.ToString(); Invalidate(); };
                var role = new ComboBox { ItemsSource = new[] { "Весь трек", "Бас", "Ударные", "Атмосфера", "Структура", "Гармония" }, SelectedIndex = Array.IndexOf(Roles32, item.Role), HorizontalAlignment = HorizontalAlignment.Stretch, VerticalAlignment = VerticalAlignment.Center };
                role.SelectionChanged += (_, _) => { if (role.SelectedIndex < 0 || index >= items.Count || items[index].Role == Roles32[role.SelectedIndex]) return; items[index] = items[index] with { Role = Roles32[role.SelectedIndex] }; Invalidate(); };
                var file = Txt(Path.GetFileName(item.File), 14, Text, true);
                ToolTip.SetTip(file, item.File);
                inputs.Children.Add(PanelBox(Line("*,160,180,38,42", file, role, slider, label, Btn("×", () => { items.RemoveAt(index); Draw(); Invalidate(); }, "plain", "Исключить файл")), new(12, 3)));
            }
            if (items.Count == 0) inputs.Children.Add(PanelBox(Stack("36,36,36", Txt("Выберите записи одного или нескольких жанров", 16, Text, true), Txt("WAV PCM 16 бит от 4 секунд или .bardref. Для формы лучше подходят полные треки.", 14, Muted), Txt("Укажите вес каждого источника от 0 до 100. Равные значения дают одинаковое влияние.", 14, Muted)), new(15)));
        }
        void Result()
        {
            var result = JsonSerializer.Deserialize<RefResult>(File.ReadAllText(output), Snake)!;
            detected = result.Audio32;
            syncTempo.IsEnabled = detected?.Bpm != null;
            syncKey.IsEnabled = useHarmony.IsEnabled = detected?.Tonic != null;
            detail.Text = detected == null ? "Профиль 3.1 · без анализа гармонии" : $"≈ {detected.Bpm?.ToString() ?? "—"} BPM     /     {detected.Key ?? "тональность неясна"}     /     Частые аккорды   {string.Join("   ", detected.Chords ?? [])}";
            string[] titles = ["Вступление", "Куплет", "Припев", "Разгон", "Дроп", "Брейк", "Финал"];
            graph.Children.Clear(); graph.ColumnDefinitions.Clear();
            var labels = new List<string>();
            for (int i = 0; i < result.Energy.Length; i++)
            {
                var probs = result.Sections[i]; int kind = Array.IndexOf(probs, probs.Max());
                var name = titles[kind];
                if (labels.LastOrDefault() != name) labels.Add(name);
                graph.ColumnDefinitions.Add(new ColumnDefinition(GridLength.Star));
                var bar = new Border { Background = Ink(kind == 4 ? Accent : kind == 5 ? Muted : Mint), CornerRadius = new CornerRadius(3, 3, 0, 0), VerticalAlignment = VerticalAlignment.Bottom, Height = 4 + 80 * result.Energy[i] };
                ToolTip.SetTip(bar, $"{i + 1}/32   ·   {name}   ·   энергия {result.Energy[i]:P0}");
                Grid.SetColumn(bar, i); graph.Children.Add(bar);
            }
            summary.Text = $"Энергия   /   пик на {(Array.IndexOf(result.Energy, result.Energy.Max()) + .5) / 32:P0} длительности";
            form.IsEnabled = detected?.Form != false;
            map.Text = string.Join("  ›  ", labels); ToolTip.SetTip(map, map.Text);
            if (!form.IsEnabled) { graph.Children.Clear(); summary.Text = "Структура проекта сохранится"; map.Text = "Для переноса формы назначьте источник «Структура» или «Весь трек»."; }
            mix.Text = $"Среднее по смеси    ·    низ {result.Target[2]:P0}    ·    верх {result.Target[3]:P1}    ·    пик к RMS {result.Target[1]:0.0} дБ";
            status.Text = $"Источников в смеси  {result.Sources}    ·    Записей  {result.Files}    ·    Секции определены приблизительно";
            if (result.Stem33 is { } stem)
            {
                rhythm.IsVisible = strips.IsVisible = true; mix.IsVisible = false;
                if (result.Groove34 is { } joint)
                {
                    string[] titles34 = ["Бочка", "Малый / хлопок", "Хай-хэт", "Бас"];
                    for (int i = 0; i < 4; i++) strips.Children.Add(Steps(titles34[i], joint.Lanes[i], i == 3 ? Accent : Mint));
                    status.Text = $"Бас вместе с бочкой   {joint.Together:P0}    ·    Тактов  {joint.Bars}    ·    Смещение слабых долей  {joint.Swing:+0%;-0%;0%}";
                    ToolTip.SetTip(status, "Доля атак баса, совпавших с бочкой. Смещение измеряется в долях шестнадцатой.");
                }
                else
                {
                    strips.Children.Add(Steps("Ударные", stem.Drums, Mint));
                    strips.Children.Add(Steps($"Бас   ·   {stem.Activity:P0}", stem.Bass, Accent));
                    status.Text = $"Профиль Trainer    ·    Записей  {result.Files}    ·    Переходов между аккордами  {stem.Transitions.Sum(row => row.Count(x => x > 0))}";
                }
            }
            save.IsEnabled = use.IsEnabled = true;
        }
        Button analyze = null!;
        var add = Btn("Добавить файлы", async () =>
        {
            try
            {
                var files = await dialog.StorageProvider.OpenFilePickerAsync(new() { Title = "Собственные WAV или профили", AllowMultiple = true, FileTypeFilter = [new("WAV / Bard Reference") { Patterns = ["*.wav", "*.bardref"] }] });
                if (files.Count == 0) return;
                foreach (var file in files) if (file.TryGetLocalPath() is { } path && !items.Any(x => x.File.Equals(path, StringComparison.OrdinalIgnoreCase))) items.Add(new(path, 70));
                Draw(); Invalidate();
            }
            catch (Exception e) { status.Text = e.Message; }
        });
        async Task Analyze()
        {
            Invalidate();
            if (!items.Any(x => x.Weight > 0)) { status.Text = "Нужен источник с ненулевым весом."; return; }
            running = new(); add.IsEnabled = inputs.IsEnabled = false; analyze.Content = "Прервать"; status.Text = "Анализирую записи…";
            try
            {
                File.WriteAllText(request, JsonSerializer.Serialize(items, Snake));
                await Backend.Run(["-m", "bard.reference31", request, output], running.Token);
                running.Token.ThrowIfCancellationRequested(); Result();
            }
            catch (OperationCanceledException) { status.Text = "Анализ остановлен."; }
            catch (Exception e) { status.Text = e.Message; ToolTip.SetTip(status, e.Message); }
            finally { running.Dispose(); running = null; add.IsEnabled = inputs.IsEnabled = true; analyze.Content = "Анализировать"; }
        }
        analyze = RefAnalyze = Btn("Анализировать", () => { if (running != null) running.Cancel(); else RefTask = Analyze(); });
        Draw(); Invalidate();
        if (refPath != null && File.Exists(refPath)) { File.Copy(refPath, output); Result(); }
        dialog.Content = PanelBox(Stack("44,32,*,34,90,29,Auto,32,40,Auto,30,46",
            Line("*,Auto,Auto", Txt("Аудиореференсы", 24, Text, true), add, analyze),
            Line("*,160,180,38,42", Txt("Запись", 13, Muted), Txt("Назначение", 13, Muted), Txt("Вес в смеси   ·   0–100", 13, Muted), Txt(""), Txt("")),
            new ScrollViewer { Content = inputs }, summary, graph, map, band, detail, Row(syncTempo, syncKey, useHarmony), controls, status,
            Line("Auto,*,Auto,Auto,Auto", Btn("Отключить", () => { ClearReference(); dialog.Close(false); }, "plain"), Txt(""), save, Btn("Отмена", () => dialog.Close(false), "plain"), use)), new(24), Bg);
        try
        {
            if (await dialog.ShowDialog<bool>(this))
            {
                var path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".bardref");
                File.Copy(output, path);
                ClearReference();
                refPath = path; if (detected == null || detected.GlobalMix) profile30 = path; refInputs = items;
                refStems = rhythm.IsVisible; refGroove = (int)Math.Round(groove.Value);
                refSound = (int)Math.Round(sound.Value); refForm = (int)Math.Round(form.Value);
                if (syncTempo.IsChecked == true && detected?.Bpm is int bpm) tempo.Text = bpm.ToString();
                if (syncKey.IsChecked == true && detected?.Tonic is int key) { tonic.SelectedIndex = key; mode.SelectedIndex = Array.IndexOf(Recipe.Modes, detected.Mode); }
                refHarmony = useHarmony.IsChecked == true && detected?.Tonic != null;
                refButton.Content = "Референсы ✓";
                Message($"Референсы включены · звук {refSound}% · структура {refForm}%");
            }
        }
        catch (Exception e) { Message(e.Message); }
        finally
        {
            running?.Cancel(); if (RefTask != null) await RefTask;
            RefTask = null; RefWindow = null;
            try { Directory.Delete(folder, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }
}
