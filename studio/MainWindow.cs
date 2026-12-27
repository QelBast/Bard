using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Input;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using Avalonia.VisualTree;

using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow : Window
{
    internal readonly StudioSession session = new();
    readonly Player player = new();
    readonly Overview timeline;
    internal readonly Piano piano;
    readonly TextBlock status = Txt("", 12, Muted), part = Txt("", 15, Text, true), stats = Txt("", 12, Muted), page = Txt("", 12, Muted),
        clock = Txt("00:00", 15, Mint, true), position = Txt("", 12, Muted), projectName = Txt("", 17, Text, true),
        vel = Txt("", 12, Accent, true), feelValue = Txt("", 12, Accent, true), swingValue = Txt("", 12, Accent, true);
    readonly TextBox prompt = new()
    {
        TextWrapping = TextWrapping.Wrap,
        AcceptsReturn = true,
        Height = 78,
        VerticalContentAlignment = VerticalAlignment.Top,
        PlaceholderText = "Например, трэп в ре миноре, 140 BPM, 96 тактов",
        Text = "Трэп в ре миноре, 140 BPM, 96 тактов, живое исполнение"
    };
    readonly ComboBox genre = List(Recipe.Labels, Array.IndexOf(Recipe.Genres, "trap")),
        tonic = List(Recipe.Keys, 2), mode = List(["Минор", "Мажор", "Дорийский", "Фригийский", "Миксолидийский"], 0),
        grid = List(["1/8", "1/16", "1/32", "1/12", "1/24", "1/48"], 1), zoom = List(["2 такта", "4 такта", "8 тактов"], 1);
    readonly TextBox tempo = new() { Text = "140" }, bars = new() { Text = "96" }, seed = new() { Text = "58" };
    readonly Slider feel = new() { Minimum = 0, Maximum = 100, Value = 60 }, swing = new() { Minimum = 50, Maximum = 66, Value = 50 },
        velocity = new() { Minimum = 1, Maximum = 127, Value = 90, Width = 95 };
    readonly Button play, generate, undo, redo, delete, export;
    readonly Grid workspace;
    readonly StackPanel parameters;
    readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromMilliseconds(12) };
    CancellationTokenSource? job;
    bool exiting, updating, loop;
    string name = "";
    string? promptApplied;
    const string Hint = "Shift + перетаскивание по партии — AI Copilot   ·   Щелчок по сетке — добавить ноту   ·   ПКМ — удалить";
    static TextBlock Txt(string text, double size = 13, string color = Text, bool bold = false) => new() { Text = text, FontSize = size, Foreground = Ink(color), FontWeight = bold ? FontWeight.SemiBold : FontWeight.Normal, VerticalAlignment = VerticalAlignment.Center, TextTrimming = TextTrimming.CharacterEllipsis };
    static ComboBox List(string[] labels, int index) => new() { ItemsSource = labels, SelectedIndex = index };
    static StackPanel Row(params Control[] items)
    {
        var p = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        foreach (var i in items) p.Children.Add(i); return p;
    }
    static Grid Line(string cols, params Control[] items)
    {
        var g = new Grid { ColumnDefinitions = new(cols), ColumnSpacing = 8 };
        for (int i = 0; i < items.Length; i++) { Grid.SetColumn(items[i], i); g.Children.Add(items[i]); }
        return g;
    }
    static Grid Stack(string rows, params Control[] items)
    {
        var g = new Grid { RowDefinitions = new(rows) };
        for (int i = 0; i < items.Length; i++) { Grid.SetRow(items[i], i); g.Children.Add(items[i]); }
        return g;
    }
    static Border PanelBox(Control child, Thickness margin, string color = SurfaceColor) => new() { Background = Ink(color), Padding = margin, Child = child, BorderBrush = Ink(Edge), BorderThickness = new Thickness(0, 0, 0, 1) };
    static Button Btn(string caption, Action action, string style = "", string? tip = null)
    {
        var b = new Button { Content = caption, VerticalAlignment = VerticalAlignment.Center };
        Avalonia.Automation.AutomationProperties.SetName(b, tip ?? caption);
        if (style != "") b.Classes.Add(style);
        if (tip != null) ToolTip.SetTip(b, tip);
        b.Click += (_, _) => action();
        return b;
    }
    static Control Field(string label, Control editor) => new StackPanel { Spacing = 3, Children = { Txt(label, 12, Muted), editor } };
    static Control Rule() => new Border { Height = 1, Background = Ink(Edge) };
    static Control Brand()
    {
        var mark = new StackPanel { Spacing = 3, Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        foreach (var height in new[] { 11, 21, 30, 17, 24, 10 }) mark.Children.Add(new Border { CornerRadius = new(3), Background = Ink(height == 30 ? Mint : Accent), Height = height, Width = 4, VerticalAlignment = VerticalAlignment.Center });
        return Row(mark, Txt("Bard", 21, Text, true), Txt("Studio", 21, Accent));
    }

    public MainWindow()
    {
        Width = 1376; Height = 872; MinWidth = 1070; MinHeight = 700; WindowStartupLocation = WindowStartupLocation.CenterScreen;
        if (Screens.Primary is { } screen)
        {
            Width = Math.Clamp(screen.WorkingArea.Width / screen.Scaling - 24, MinWidth, Width);
            Height = Math.Clamp(screen.WorkingArea.Height / screen.Scaling - 48, MinHeight, Height);
        }
        timeline = new(session, Refresh, Stop, Message, (start, end) => _ = OpenCopilot(start, end));
        piano = new(session, Refresh, StopPreview, Message) { Focusable = true };
        ToolTip.SetTip(timeline, "Shift и перетаскивание — выделить такты для Copilot. Перетащите заголовок для смены порядка. M — выключить, S — соло.");
        play = Btn("▶", Toggle, "primary", "Воспроизвести или приостановить · Пробел");
        play.Width = 44; play.FontSize = 16;
        var repeat = Btn("↻", () => { }, "plain", "Повторять видимые такты");
        repeat.FontSize = 19;
        repeat.Click += (_, _) => { loop = !loop; repeat.Foreground = Ink(loop ? Mint : Muted); repeat.Background = Ink(loop ? Edge : SurfaceColor); player.Update(session, loop); };
        preview = Btn("Фрагмент", async () => await RenderAudio(false), "", "Синтезировать видимые такты с эффектами");
        var transport = Row(Btn("◀│", () => Seek(0), "plain", "К началу"), play, Btn("■", () => Seek(session.Page * session.Song.Bar), "plain", "Стоп"), clock, position, repeat, preview);
        clock.Width = 52; position.Width = 95;
        export = Btn("Экспорт  ▾", Export, "");
        var project = Btn("Проект  ▾", () => { }, "plain", "Создать, открыть или импортировать MIDI"); project.Click += (_, _) => ProjectMenu(project);
        var actions = Row(project, Btn("Сохранить", () => _ = Save(), "", "Ctrl + S"), export);
        var header = PanelBox(Line("277,*,Auto", Brand(), transport, actions), new Thickness(21, 0));
        generate = Btn("Создать трек", () => _ = Generate(), "primary");
        generate.HorizontalAlignment = HorizontalAlignment.Stretch;
        generate.Height = 43; generate.FontSize = 15;
        refButton.Click += async (_, _) => await References();
        refButton.Foreground = Ink(Mint);
        refButton.Padding = new Thickness(6, 0);
        Closed += (_, _) => ClearReference();
        var bassButton = Btn("Звук", () => _ = BassDesigner(genre.SelectedIndex), "", "Бас, ударные, синтезаторы и пространство");

        var apply = Btn("Заполнить поля", ParsePrompt, "plain", "Перенести распознанные параметры в поля");
        apply.Foreground = Ink(Accent); apply.Padding = new(4, 0);
        var random = Btn("↻", () => seed.Text = Random.Shared.Next(1, 1000000).ToString(), "", "Выбрать случайный номер варианта");
        random.FontSize = 18;
        InitStyle(); InitComposer(); chatButton.Click += async (_, _) => await AssistantHub();
        parameters = new StackPanel
        {
            Spacing = 8,
            Children ={

            new StackPanel{Spacing=3,Children={Line("*,Auto,Auto",Txt("Идея",13,Muted),chatButton,apply),prompt}},
            Field("Жанр",Line("*,Auto",genre,bassButton)),Line("*,110",styleButton,composerButton),
            Line("*,*",Field("Темп · BPM",tempo),Field("Такты",bars)),
            Line("86,*",Field("Тоника",tonic),Field("Лад",mode)),
            Field("Номер варианта",Line("*,Auto,Auto",seed,random,refButton)),Rule(),
            Line("*,Auto",Txt("Выразительность",13),feelValue),feel,
            Line("*,Auto",Txt("Свинг",13),swingValue),swing,
        }
        };
        prompt.LostFocus += (_, _) => { if (promptApplied != prompt.Text && !string.IsNullOrWhiteSpace(prompt.Text)) ParsePrompt(); };
        void Compact()
        {
            bool tight = Height < 800;
            prompt.Height = tight ? 48 : 82;
            parameters.Spacing = tight ? 3 : 10;
            feel.Height = swing.Height = tight ? 32 : 46;
            random.Height = tight ? 32 : 36;
        }
        PropertyChanged += (_, e) => { if (e.Property == HeightProperty || e.Property == BoundsProperty) Compact(); };
        Compact();
        var side = PanelBox(Sidebar(), new(18, 14));
        side.BorderThickness = new(0, 0, 1, 0);
        undo = Btn("↶", () => History(true), "plain", "Отменить · Ctrl + Z");
        redo = Btn("↷", () => History(false), "plain", "Вернуть · Ctrl + Y");
        undo.FontSize = redo.FontSize = 22;

        delete = Btn("Удалить", () => { Edit(session.Delete); }, "plain", "Delete");
        var tools = Row(Txt("Сетка", 12, Muted), grid, zoom, Btn("‹", () => Page(-1), "", "Назад"), page, Btn("›", () => Page(1), "", "Вперёд"));
        variant = Btn("Вариант партии", async () => await Generate(true), "", "Заменить только выбранную партию. Ctrl+Z вернёт прежние ноты.");
        var rollHeader = PanelBox(Line("*,Auto,Auto", part, variant, tools), new(15, 0));
        rollHeader.BorderThickness = new(0, 1);
        var foot = PanelBox(Line("Auto,*,Auto", layers, Txt("Alt + щелчок по слою — сменить партию", 12, Muted), Row(vel, velocity, delete)), new(15, 0));
        workspace = Workshop(rollHeader, foot);
        var main = BuildDock(side);
        Content = Stack("63,*,31", header, main, PanelBox(Line("Auto,*,Auto,Auto", Txt("BARD   /   5.4", 11, Mint, true), status, Row(Btn("Версии", () => _ = VersionDialog(), "plain"), layoutMenu, Btn("Модели", () => _ = ModelDialog(), "plain")), levelMeter), new(18, 0), "#161A1D"));
        grid.SelectionChanged += (_, _) => { session.Step = grid.SelectedIndex switch { 0 => 240, 2 => 60, 3 => 160, 4 => 80, 5 => 40, _ => 120 }; piano.InvalidateVisual(); };
        zoom.SelectionChanged += (_, _) => { session.Bars = 2 << zoom.SelectedIndex; session.Choose(session.Index, session.Page * session.Song.Bar); Refresh(); };
        genre.SelectionChanged += (_, _) => { if (!updating && genre.SelectedIndex >= 0) { promptApplied = prompt.Text; tempo.Text = Recipe.Tempos[genre.SelectedIndex].ToString(); mode.SelectedIndex = Recipe.Scales[genre.SelectedIndex]; } };
        feel.ValueChanged += (_, _) => SliderLabels(); swing.ValueChanged += (_, _) => SliderLabels(); SliderLabels();
        velocity.ValueChanged += (_, _) =>
        {
            if (!updating && session.Selected != null) Edit(() => session.Transform(n => n with { Velocity = (int)Math.Round(velocity.Value) }));
        };
        timer.Tick += (_, _) =>
        {
            ObserveLoad(); player.Tick(session); levelMeter.Set(player.Peak, motion);
            if (!player.Live && loop && (!player.Playing || session.Cursor >= (session.Page + session.Bars) * session.Song.Bar || session.Cursor < session.Page * session.Song.Bar))
            {
                Stop(); session.Cursor = session.Page * session.Song.Bar; Toggle(); return;
            }
            if (!player.Playing) { var error = player.Error; Stop(); Refresh(); Message(error ?? "Воспроизведение завершено."); return; }
            if (player.Live && view == 0) Message($"Аудио {player.Cost} %   ·   Пик {player.Peak} %   ·   Пропуски {player.Underruns}   ·   {ModeTitle()}");
            if (session.Cursor / session.Song.Bar >= session.Page + session.Bars || session.Cursor / session.Song.Bar < session.Page)
            {
                session.Page = Math.Min(session.Cursor / session.Song.Bar, Math.Max(0, session.Song.End / session.Song.Bar - session.Bars)); session.Center(); RefreshWorkshop();
            }
            DisplayTime(); timeline.InvalidateVisual(); piano.InvalidateVisual(); clips.InvalidateVisual(); curve.InvalidateVisual();
        };
        Closing += async (_, e) =>
        {
            if (exiting || !session.Dirty && job == null) { Stop(); return; }
            e.Cancel = true;
            if (await Confirm(job == null ? "Закрыть без сохранения правок?" : "Прервать операцию и закрыть студию?"))
            {
                job?.Cancel(); exiting = true; Close();
            }
        };
        var demo = Path.Combine(AppContext.BaseDirectory, "Demo.bard");
        if (!File.Exists(demo)) demo = Path.Combine(Backend.Root, "runs", "Trap43", "track.bard");
        if (File.Exists(demo)) Load(demo, "Trap 43");
        else
        {
            session.Open(Song.Blank());
            name = "Новый проект"; Refresh(); Message("Откройте проект Bard или создайте трек.");
        }
        promptApplied = prompt.Text;
        if (!Environment.GetCommandLineArgs().Contains("--check")) Opened += async (_, _) => await Calibrate(false);
    }
    void SliderLabels() { feelValue.Text = $"{feel.Value:0} %"; swingValue.Text = $"{swing.Value:0} %"; }
    void Message(string info) { status.Text = info; ToolTip.SetTip(status, info); }
    void DisplayTime()
    {
        clock.Text = TimeSpan.FromSeconds(session.Cursor * (double)session.Song.Tempo / session.Song.Ppq / 1e6).ToString(@"mm\:ss");
        position.Text = $"Такт {session.Cursor / session.Song.Bar + 1} / {session.Song.End / session.Song.Bar}";
        page.Text = $"{session.Page + 1}–{Math.Min(session.Length, session.Page + session.Bars)}";
    }
    void Refresh()
    {
        if (session.Song == null) return;
        layers.Content = piano.Layers.Any(i => i != session.Index) ? "Слои · " + piano.Layers.Count(i => i != session.Index) : "Слои";
        if (session.ValidateFrozen()) displayedTrack = 0;
        RefreshWorkshop(); player.Update(session, loop);
        if (displayedTrack != session.Index && sounds.Classes.Contains("tabOn")) LibraryView();
        if (displayedTrack != session.Index && mixer.IsVisible && switchMix.Classes.Contains("tabOn")) DrawMixer();
        Title = "Bard Studio 5.4  ·  " + name + (session.Dirty ? " *" : "");
        ToolTip.SetTip(projectName, name); projectName.Text = name + (session.Dirty ? "  •" : "");
        stats.Text = $"{session.Song.Bpm} BPM     /     4⁄4     /     {session.Song.End / session.Song.Bar} тактов";
        part.Text = Ru(session.Part.Name); part.Foreground = Ink(Hue(session.Index));
        undo.IsEnabled = session.CanUndo; redo.IsEnabled = session.CanRedo;
        updating = true;
        vel.Text = session.Selection.Count > 1 ? $"Нот: {session.Selection.Count}" : session.Selected is { } n ? $"{Pitch(n.Pitch)}   ·   Сила {n.Velocity}" : "Выберите ноту";
        velocity.IsEnabled = delete.IsEnabled = session.Selected != null;
        if (session.Selected != null) velocity.Value = session.Selected.Velocity;
        updating = false;
        DisplayTime(); timeline.InvalidateVisual(); piano.InvalidateVisual(); clips.InvalidateVisual(); curve.InvalidateVisual();
    }
    void History(bool back) { Stop(); session.History(back); displayedTrack = 0; Refresh(); Message(back ? "Действие отменено." : "Действие повторено."); }
    void Page(int d) { Stop(); session.Choose(session.Index, Math.Clamp(session.Page + d * session.Bars, 0, Math.Max(0, session.Song.End / session.Song.Bar - session.Bars)) * session.Song.Bar); Refresh(); }
    void Stop() { StopPreview(); timer.Stop(); player.Stop(); levelMeter.Set(0, false); play.Content = "▶"; }
    void Seek(int tick) { Stop(); session.Choose(session.Index, tick); Refresh(); }
    void Toggle()
    {
        if (job != null) return;
        if (player.Playing) { Stop(); return; }
        try { StopPreview(); adaptive.Start(); playbackSamples = peakCost = lastCost = lastMiss = 0; player.Start(session, loop); timer.Start(); play.Content = "Ⅱ"; Message(player.Live ? "Запускаю аудиодвижок…" : "Облегчённый режим MIDI без синтеза и эффектов."); }
        catch (Exception ex) { Stop(); Message(ex.Message); }
    }
    internal void Load(string path, string caption)
    {
        var song = Song.Load(path); versions.Current = null; piano.Layers.Clear();
        Stop(); arrangement.Offset = default; displayedTrack = 0; session.Open(song); name = caption; Refresh(); Message(song.StudioMix.Values.Any(m => m.Plugins?.Length > 0) ? "Проект содержит плагины. Для их подключения откройте «Тембры» и выберите доверенные файлы." : Hint);
    }
    internal Recipe Read()
    {
        int Num(TextBox box, int min, int max, string field)
        {
            if (!int.TryParse(box.Text, out int n) || n < min || n > max) throw new InvalidOperationException($"{field}: укажите число от {min} до {max}.");
            return n;
        }
        var r = new Recipe(genre.SelectedIndex, Num(tempo, 40, 220, "Темп"), tonic.SelectedIndex, mode.SelectedIndex, Num(bars, 64, 256, "Такты"), Num(seed, 0, 99999999, "Сид"), (int)Math.Round(feel.Value), (int)Math.Round(swing.Value));
        if (r.Bars % 4 != 0) throw new InvalidOperationException("Количество тактов должно быть кратно четырём.");
        return r;
    }
    void ParsePrompt()
    {
        try
        {
            var r = Read().Parse(prompt.Text ?? "");
            ApplyRecipe(r);
            promptApplied = prompt.Text; Message("Проверьте поля. Поддерживаются жанр, темп, тональность, длительность, свинг и номер варианта.");
        }
        catch (Exception ex) { Message(ex.Message); }
        finally { updating = false; }
    }
    async Task<bool> Confirm(string question, Window? owner = null)
    {
        var dialog = new Window { Title = "Bard Studio", Width = 530, Height = 150, CanResize = false, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        dialog.Content = PanelBox(Stack("*,Auto", Txt(question, 14), Row(Btn("Отмена", () => dialog.Close(false)), Btn("Продолжить", () => dialog.Close(true), "primary"))), new(20));
        return await dialog.ShowDialog<bool>(owner ?? this);
    }
    internal async Task Generate(bool single = false, HookChoice? choice = null, Recipe? rebuild = null)
    {
        if (job != null) { job.Cancel(); return; }
        try
        {
            Stop();
            if (choice == null && rebuild == null && promptApplied != prompt.Text) ParsePrompt();
            if (choice == null && rebuild == null && promptApplied != prompt.Text) return;
            if (single && session.Song.Pinned.Contains(session.Index)) throw new InvalidOperationException("Сначала открепите партию.");
            var r = LockedRecipe(choice?.Recipe ?? rebuild ?? Read());
            SnapshotNow(choice == null ? "До генерации" : "До перестройки");
            var parent = versions.Current;
            if (!File.Exists(Backend.Python)) throw new InvalidOperationException("Для генерации откройте приложение из папки Bard с установленным движком и весами.");
            var path = Path.Combine(Backend.Root, "runs", "studio", DateTime.Now.ToString("yyyyMMdd-HHmmss") + "-" + Guid.NewGuid().ToString("N")[..5]);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            switchCreate.RaiseEvent(new Avalonia.Interactivity.RoutedEventArgs(Button.ClickEvent));
            preview.IsEnabled = false; job = new(); sounds.IsEnabled = switchMix.IsEnabled = switchCreate.IsEnabled = false;
            generate.Content = "Отменить"; workspace.IsEnabled = parameters.IsEnabled = false;
            if (single)
            {
                int number = Random.Shared.Next(1, 99999999);
                r = r with { Bars = session.Song.End / session.Song.Bar, Tempo = session.Song.Bpm, Seed = number };
                var context = path + ".bard";
                session.Song.Save(context);
                try
                {
                    Message("Создаю вариант партии «" + Ru(session.Part.Name) + "». Остальные партии останутся без изменений.");
                    await Backend.Run([.. GenerationArgs(r, path), .. ComposerArguments(["--context", context, "--replace", session.Part.Name])], job.Token);
                    var other = Song.Load(Path.Combine(path, "track.bard")).Tracks.Single(t => t.Name == session.Part.Name);
                    if (other.Notes.Count == 0) throw new InvalidOperationException("Вариант пуст. Попробуйте ещё раз.");
                    session.Replace(session.Part.Notes.ToArray(), other.Notes.ToArray());
                    session.Selected = null; session.Center(); seed.Text = number.ToString(); Refresh();
                    RememberResult("Вариант · " + Ru(other.Name));
                    Message($"Новый вариант партии «{Ru(other.Name)}». Ctrl+Z вернёт прежние ноты.");
                }
                finally { File.Delete(context); }
                return;
            }
            Message("Composer v4 создаёт 11 партий…");
            if (choice == null) await CreateTrack(r, path, job.Token);
            else
            {
                Message("Создаю аранжировку вокруг выбранного мотива…");
                var file = path + ".hook.json";
                try
                {
                    File.WriteAllText(file, System.Text.Json.JsonSerializer.Serialize(choice.Notes));
                    await CreateTrack(r, path, job.Token, "--chosen-hook", file);
                    job.Token.ThrowIfCancellationRequested();
                }
                finally { File.Delete(file); }
                ApplyRecipe(r);
                promptApplied = prompt.Text = $"{genre.SelectedItem}, {Recipe.Keys[r.Key]} {mode.SelectedItem}, {r.Tempo} BPM, {r.Bars} тактов, сид {r.Seed}";
            }
            if (choice == null && (rebuild != null || session.Song.Pinned.Count > 0)) ApplyRecipe(r);
            AudioReview? production = null;
            string? productionError = null;
            if (AutoDirector)
            {
                Message("Production Director проверяет баланс по секциям…");
                try { production = await DirectProduction(path, job.Token); }
                catch (Exception ex) when (ex is not OperationCanceledException) { productionError = ex.Message; }
            }
            job.Token.ThrowIfCancellationRequested();
            Load(Path.Combine(path, "track.bard"), $"{genre.SelectedItem}  ·  {r.Seed}");
            if (production is { Changes.Length: > 0 }) session.ApplyProduction(production);
            versions.Current = parent; Message("Готово. Проект записан в " + path); RememberResult((choice == null ? "Генерация · " : "Новый мотив · ") + r.Seed);
            if (production != null)
            {
                Refresh();
                Message($"Production Director · {production.Before:0.0} → {production.After:0.0} · {production.Title}");
            }
            if (productionError != null) Message("Открыт исходный проект. " + productionError);
            if (choice != null && session.Song.HookComposer is { Manual: true } report)
            {
                session.Choose(session.Song.Tracks.FindIndex(t => t.Role == "lead"), (report.Bar - 1) * session.Song.Bar);
                SetView(0); Refresh(); Message("Новая аранжировка открыта. Исходник сохранён в «Версиях».");
                if (choice.Learn) try { RecordHook(Recipe.Genres[r.Genre], choice.Notes, null, 1); } catch (Exception e) { Message("Трек открыт. Не удалось записать оценку. " + e.Message); }
            }
        }
        catch (OperationCanceledException) { Message("Генерация отменена. Исходный проект сохранён в редакторе."); }
        catch (Exception ex) { Message(ex.Message); }
        finally { job?.Dispose(); job = null; generate.Content = "Создать трек"; preview.IsEnabled = workspace.IsEnabled = parameters.IsEnabled = sounds.IsEnabled = switchCreate.IsEnabled = switchMix.IsEnabled = true; }
    }
    async Task Open(bool midiOnly = false)
    {
        if (job != null) return;
        Stop();
        try
        {
            var f = (await StorageProvider.OpenFilePickerAsync(new() { Title = "Открыть проект", AllowMultiple = false, FileTypeFilter = [new("Bard / MIDI") { Patterns = midiOnly ? ["*.mid", "*.midi"] : ["*.bard", "*.mid", "*.midi"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (f == null || session.Dirty && !await Confirm("Открыть другой проект без сохранения правок?")) return;
            if (!Path.GetExtension(f).Equals(".bard", StringComparison.OrdinalIgnoreCase)) await Import(f); else Load(f, Path.GetFileNameWithoutExtension(f));
        }
        catch (Exception e) { Message(e.Message); }
    }
    async Task Save()
    {
        if (job != null) return;
        try
        {
            var f = await Pick("bard", "Сохранить проект", name);
            if (f == null) return;
            session.Song.Save(f); session.MarkSaved(); name = Path.GetFileNameWithoutExtension(f); Refresh(); Message("Сохранено: " + f);
        }
        catch (Exception e) { Message(e.Message); }
    }
    async Task<string?> Pick(string ext, string title, string stem)
    {
        var safe = string.Concat(stem.Select(c => Path.GetInvalidFileNameChars().Contains(c) ? '_' : c));
        var file = await StorageProvider.SaveFilePickerAsync(new() { Title = title, SuggestedFileName = safe + "." + ext, DefaultExtension = ext, ShowOverwritePrompt = true, FileTypeChoices = [new(ext.ToUpper()) { Patterns = ["*." + ext] }] });
        return file?.TryGetLocalPath();
    }
    internal static string VoiceSettings53(Part part)
    {
        double First(string k) => part.Curves[k].First().Value;
        string[] keys = ["attack53", "decay53", "fm53", "noise53", "cutoff53", "body53", "drive53", "motion53"];
        return System.Text.Json.JsonSerializer.Serialize(new
        {
            schema = "bard.voice/1",
            genre = new[] { "trap", "dark-trap", "hard-trap", "trap-metal" }[(int)Math.Round(First("genre53") * 3)],
            role = part.Role,
            family = Family53[1 + (int)Math.Round(First("family53") * 3)],
            variation = Enumerable.Range(0, 3).Select(i => 2 * First("var53_" + i) - 1).ToArray(),
            parameters = keys.ToDictionary(k => k, First)
        });
    }
    void Export()
    {
        if (job != null) return;
        var all = new MenuItem { Header = "MIDI · все партии" };
        var one = new MenuItem { Header = "MIDI · " + Ru(session.Part.Name) };
        all.Click += async (_, _) => await Midi(false); one.Click += async (_, _) => await Midi(true);
        var mixMidi = new MenuItem { Header = "MIDI · громкость CC7" };
        mixMidi.Click += async (_, _) => await Midi(false, true);
        var sound = new MenuItem { Header = "Проект SoundCraft" };
        sound.Click += async (_, _) => await SaveSound();
        var wav = new MenuItem { Header = "Стереомикс WAV" };
        wav.Click += async (_, _) => await RenderAudio(true);
        var stems = new MenuItem { Header = "Дорожки WAV · ZIP" };
        stems.Click += async (_, _) => await RenderAudio(true, stems: true);
        var bridge = new MenuItem { Header = "Bard Bridge · MIDI для VST3" };
        bridge.Click += (_, _) =>
        {
            try
            {
                var folder = Bridge.Publish(session.Song, Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Bard Studio", "Bridge"));
                Message("В Bard Bridge нажмите «Обновить». MIDI сохранены в " + folder);
            }
            catch (Exception e) { Message(e.Message); }
        };
        var preset = new MenuItem { Header = "Пресет инструмента · " + Ru(session.Part.Name), IsEnabled = session.Part.Curves.ContainsKey("family53") };
        preset.Click += async (_, _) =>
        {
            try
            {
                var part = session.Part;
                var content = VoiceSettings53(part);
                var path = await Pick("bardvoice", "Сохранить начальные настройки инструмента", part.Name);
                if (path == null) return;
                await File.WriteAllTextAsync(path, content);
                Message("Пресет сохранён в " + path);
            }
            catch (Exception ex) { Message(ex.Message); }
        };
        var menu = new ContextMenu { ItemsSource = new[] { all, one, mixMidi, bridge, wav, stems, preset, sound } };
        menu.Open(export);
    }
    async Task Midi(bool one, bool automation = false)
    {
        try
        {
            var f = await Pick("mid", "Экспорт MIDI", one ? session.Part.Name : name);
            if (f == null) return;
            BardStudio.Midi.Save(session.Song, f, one ? session.Index : null, automation);
            Message("MIDI сохранён: " + f);
        }
        catch (Exception e) { Message(e.Message); }
    }
    async Task SaveSound()
    {
        var temp = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".bard");
        try
        {
            var f = await Pick("scraft", "Экспорт SoundCraft", name);
            if (f == null) return;
            session.Song.Save(temp); export.IsEnabled = false;
            Message("SoundCraft создаёт и проверяет сессию…");
            await Backend.Run(["-m", "bard.studio", temp, f], CancellationToken.None);
            Message("Сессия SoundCraft сохранена: " + f);
        }
        catch (Exception e) { Message(e.Message); }
        finally { export.IsEnabled = true; File.Delete(temp); }
    }
    void Edit(Action action)
    {
        StopPreview();
        try { action(); Refresh(); }
        catch (Exception ex) { Message(ex.Message); }
    }
    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        if (e.Handled || job != null) return;
        if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.K) { _ = OpenCopilot(); e.Handled = true; return; }
        if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.S) _ = Save();
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.O) _ = Open();
        else if (e.Source is TextBox || e.Source is Control ctrl && ctrl.FindAncestorOfType<TextBox>() != null) return;
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.Z) History(true);
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.Y) History(false);
        else if (ClipKey(e)) { }
        else if (view != 0 && e.Key != Key.Space) return;
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.C) { session.Copy(); Message("Щёлкните по линейке тактов в редакторе нот и нажмите Ctrl+V."); }
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.V) Edit(session.Paste);
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.A) Edit(() => session.Selection = session.Part.Notes.Where(n => n.Start >= session.Page * session.Song.Bar && n.Start < (session.Page + session.Bars) * session.Song.Bar).ToHashSet());
        else if (e.Key == Key.Space) Toggle();
        else if (session.Selected is { } note && e.Key is Key.Left or Key.Right or Key.Up or Key.Down)
        {
            StopPreview();
            var vertical = e.Key == Key.Up || e.Key == Key.Down;
            int direction = e.Key == Key.Left || e.Key == Key.Down ? -1 : 1;
            var shift = e.KeyModifiers.HasFlag(KeyModifiers.Shift);
            int dt = direction * session.Step;
            Tone Move(Tone note) => vertical ? note with { Pitch = note.Pitch + direction * (shift ? 12 : 1) } :
              note with { Start = note.Start + (shift ? 0 : dt), End = note.End + dt };
            var next = Move(note); Edit(() => session.Transform(Move));
            if (session.Selected == next && (next.Pitch > session.Top || next.Pitch <= session.Top - 15))
            {
                session.Top = Math.Clamp(next.Pitch + 7, 14, 127); Refresh();
            }
        }
        else if (e.Key == Key.Delete && session.Selected != null) Edit(session.Delete);
        else return;
        e.Handled = true;
    }
}


