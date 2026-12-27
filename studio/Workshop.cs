using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using Avalonia.Threading;
using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow
{
    ClipLane clips = null!;
    CurveLane curve = null!;
    readonly TextBlock clipInfo = Txt("", 13, Text, true), curveInfo = Txt("", 13, Text, true);
    readonly ComboBox duration = List(["1 такт", "2 такта", "4 такта", "8 тактов"], 2);
    readonly ComboBox target = new() { Width = 207 };
    readonly List<string> targets = [];
    readonly Button[] tabs = new Button[3];
    readonly Control[] editors = new Control[3];
    int view;
    Fragment? copied;
    bool motion = true;
    readonly LevelMeter levelMeter = new() { Width = 118 };
    readonly ScrollViewer arrangement = new() { HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled };
    readonly Dictionary<Control, int> transitions = new();
    void Reveal(Control c)
    {
        if (!motion) return;
        int token = transitions.GetValueOrDefault(c) + 1;
        transitions[c] = token;
        var start = System.Diagnostics.Stopwatch.StartNew();
        c.Opacity = .42;
        DispatcherTimer.Run(() =>
        {
            if (transitions[c] != token) return false;
            double t = motion ? Math.Min(1, start.Elapsed.TotalMilliseconds / 150) : 1;
            c.Opacity = 1 - .58 * (1 - t) * (1 - t);
            return t < 1;
        }, TimeSpan.FromMilliseconds(16));
    }
    internal void SetView(int mode)
    {
        view = mode;
        for (int i = 0; i < 3; i++)
        {
            editors[i].IsVisible = i == mode;
            tabs[i].Classes.Set("tabOn", i == mode);
            tabs[i].Foreground = Ink(i == mode ? Mint : Muted);
        }
        if (session.Song != null)
        {
            if (mode == 1) clips.Locate(session.Cursor / session.Song.Bar);
            if (mode == 2) Targets();
            Reveal(editors[mode]); Refresh();
            Message(mode switch { 1 => "Щёлкните по такту для разреза  ·  ↑ ↓ — транспозиция  ·  Ctrl и перетаскивание — копия", 2 => "Кривая управляет параметром на всей дорожке. За крайними точками значение постоянно.", _ => Hint });
        }
    }
    void Targets()
    {
        var entries = new List<(string key, string label)> { ("level", "Громкость"), ("pan", "Панорама"), ("echo", "Эхо") };
        if (session.Part.Role == "lead" && session.Part.Curves.ContainsKey("tone38_2")) entries.AddRange([("bend39", "Pitch Bend · центр 50 %"), ("expression39", "Экспрессия · CC11")]);
        if (session.Part.Curves.ContainsKey("tone38_2") && session.Mix(session.Index).Instrument == "auto") entries.AddRange([("width38", "Стереоширина"), ("space38", "Реверберация")]);
        if (session.Part.Curves.ContainsKey("bell47") && session.Mix(session.Index).Instrument == "auto")
            entries.AddRange([("bell47", "Лид · Звон"), ("grit47", "Лид · Перегруз")]);
        if (session.Part.Curves.ContainsKey("edge47") && session.Mix(session.Index).Instrument is "808" or "growl")
            entries.Add(("edge47", "Бас · Перегруз"));
        if (session.Part.Curves.ContainsKey("realism55")) entries.Add(("realism55", "Характер игры"));
        if (session.Part.Curves.ContainsKey("impact55")) entries.Add(("impact55", "Атака · слой"));
        if (session.Part.Curves.ContainsKey("lab54")) entries.AddRange(LabParams.Select(p => (p.Key, "Лаб · " + p.Title)));
        if (session.Part.Curves.ContainsKey("family53")) entries.AddRange([("mix53", "Инструмент · Доля"), ("attack53", "Инструмент · Атака"), ("decay53", "Инструмент · Затухание"), ("fm53", "Инструмент · FM"), ("noise53", "Инструмент · Шум"), ("cutoff53", "Инструмент · Фильтр"), ("body53", "Инструмент · Корпус"), ("drive53", "Инструмент · Перегруз"), ("motion53", "Инструмент · Вибрато")]);
        if (session.Part.Curves.ContainsKey("scan52")) entries.AddRange([("scan52", "Волны · Переход A/B"), ("detune52", "Волны · Расстройка"), ("mod52", "Волны · Модуляция")]);
        if (session.Part.Curves.ContainsKey("color51")) entries.Add(("color51", "Тембр · Яркость атаки"));
        if (session.Part.Curves.ContainsKey("punch50")) entries.Add(("punch50", "Ударные · Атака"));
        if (session.Part.Curves.ContainsKey("bite50")) entries.AddRange([("bite50", "Бас · Насыщение"), ("bend39", "Бас · Pitch Bend")]);
        if (session.Part.Curves.ContainsKey("sub48")) entries.Add(("sub48", "Бас · Чистый саб"));
        if (session.Part.Curves.ContainsKey("room48")) entries.Add(("room48", "Ударные · Пространство"));
        if (session.Part.Curves.ContainsKey("reverse48")) entries.AddRange([("reverse48", "Переход · Реверс"), ("impact48", "Переход · Удар")]);
        if (session.Part.Curves.ContainsKey("resynth") && session.Mix(session.Index).Instrument == "neural") entries.Add(("resynth", "Ресинтез баса"));
        if (session.Part.Role == "drums") entries.Add(("rise", "Подъём перед дропом"));
        if (session.Part.Role == "bass" || session.Mix(session.Index).Instrument is "neural" or "growl" or "808" or "reese" or "wobble" or "sub")
            entries.AddRange([("motion", "Бас · Движение"), ("drive", "Бас · Насыщение")]);
        if (session.Mix(session.Index).Instrument == "neural")
            entries.AddRange([("morph", "Форма волны"), ("fm", "Индекс FM"), ("cutoff", "Яркость"), ("lfo", "Частота LFO")]);
        if (session.Part.Role == "bass") entries.AddRange([("duck", "Сайдчейн · глубина"), ("release", "Сайдчейн · возврат")]);
        foreach (var plug in session.Rack(session.Index).Where(p => p.Connected))
            entries.AddRange(plug.Defaults.Keys.Select(p => ($"{plug.Id}/{p}", $"{plug.Label} · {p}")));
        if (targets.SequenceEqual(entries.Select(x => x.key))) return;
        targets.Clear(); targets.AddRange(entries.Select(x => x.key));
        target.ItemsSource = entries.Select(x => x.label).ToArray();
        target.SelectedIndex = 0; curve.Key = targets[0];
    }

    Grid Workshop(Control noteHeader, Control noteFooter)
    {
        clips = new(session, Refresh, Stop, Message);
        curve = new(session, Refresh);
        target.SelectionChanged += (_, _) =>
        {
            if (target.SelectedIndex >= 0 && target.SelectedIndex < targets.Count)
            {
                curve.Key = targets[target.SelectedIndex]; curve.InvalidateVisual();
            }
        };
        void Scroll(int direction)
        {
            Stop();
            int bar = Math.Clamp(clips.First + direction * clips.Span, 0, session.Length - 1);
            session.Choose(session.Index, bar * session.Song.Bar); clips.Locate(bar); Refresh();
        }
        var clipTools = Row(Btn("‹", () => Scroll(-1), "", "Предыдущие такты"),
            Btn("›", () => Scroll(1), "", "Следующие такты"),
            Btn("Разрезать", () => ClipAction(() => session.Split(clips.At)), "", "Разрезать перед выбранным тактом"),
            Btn("Склеить", () => ClipAction(() => session.Join(clips.At)), "", "Соединить со следующим клипом"),
            Btn("Дубль", Duplicate, "", "Скопировать сразу за клипом · Ctrl+D"),
            Btn("Удалить", () => ClipAction(() => session.ClearClip(clips.At)), "plain", "Очистить ноты клипа"));
        var clipHeader = PanelBox(Line("*,Auto", clipInfo, clipTools), new(15, 0));
        var clipFooter = PanelBox(Line("*,Auto", Txt("Перетащите клип или правый край  ·  Ctrl + C / V", 12, Muted),
            Row(duration, Btn("Продолжить", async () => await ContinueClip(1 << duration.SelectedIndex), "primary", "Написать следующие такты с помощью Bard Small"))), new(15, 0));
        var automationHeader = PanelBox(Line("*,Auto", curveInfo, Row(target, Btn("Форма", () => _ = AutomationShape(), "", "Создать кривую в видимых тактах"), Btn("Сбросить", () => Edit(() => session.SetCurve(curve.Key, []))),
            Btn("‹", () => Page(-1)), Btn("›", () => Page(1)))), new(15, 0));
        editors[0] = Stack("52,*,40", noteHeader, piano, noteFooter);
        editors[1] = Stack("52,*,40", clipHeader, clips, clipFooter);
        editors[2] = Stack("52,*,40", automationHeader, curve, PanelBox(Txt("Щелчок добавляет точку   ·   Перетащите для правки   ·   Правая кнопка удаляет точку", 12, Muted), new(15, 0)));
        var labels = new[] { "Ноты", "Клипы", "Автоматизация" };
        for (int i = 0; i < 3; i++)
        {
            int mode = i; tabs[i] = Btn(labels[i], () => SetView(mode), "plain");
            tabs[i].Padding = new(10, 6);
        }
        var copilot = Btn("AI Copilot", () => _ = OpenCopilot(), "", "Изменить выделение · Ctrl + K");
        copilot.Background = Ink("#21413E"); copilot.Foreground = Ink(Mint);
        copilot.FontWeight = Avalonia.Media.FontWeight.SemiBold;
        var top = PanelBox(Line("*,Auto,Auto,Auto,Auto", projectName, copilot, stats, Row(tabs), Row(undo, redo)), new(15, 0));
        var holder = new Grid(); editorHost = holder;
        foreach (var editor in editors) holder.Children.Add(editor);
        SetView(0);
        arrangement.Content = timeline; var layout = Stack("49,1.45*,*", top, arrangement, holder); return layout;
    }
    void RefreshWorkshop()
    {
        int count = session.Song.Tracks.Count - 1;
        ResizePanels();
        timeline.MinHeight = session.Song.Tracks.Count > 12 ? 44 + (session.Song.Tracks.Count - 1) * 24 : 0;
        if (view == 1)
        {
            clips.Locate(session.Cursor / session.Song.Bar);
            var (a, b) = session.Region(clips.At);
            clipInfo.Text = $"{Ru(session.Part.Name)}   /   {a + 1}–{b}   ·   такт {clips.At + 1}";
            clipInfo.Foreground = Ink(Hue(session.Index));
        }
        if (view == 2)
        {
            Targets();
            curveInfo.Text = $"{Ru(session.Part.Name)}  /  {session.Page + 1}–{Math.Min(session.Length, session.Page + session.Bars)}";
            curveInfo.Foreground = Ink(Hue(session.Index)); curve.InvalidateVisual();
        }
        variant.IsEnabled = !session.Song.Pinned.Contains(session.Index) && session.Song.Tracks.Count == 12 && session.Length >= 64 && session.Song.Markers().Any();
    }
    void ClipAction(Action edit)
    {
        Stop();
        Edit(edit);
    }
    void Duplicate()
    {
        var (a, b) = session.Region(clips.At);
        ClipAction(() => session.Place(session.ReadClip(a), b));
    }
    bool ClipKey(KeyEventArgs e)
    {
        if (view != 1) return false;
        if (e.Key is Key.Up or Key.Down)
        {
            int step = e.Key == Key.Up ? 1 : -1;
            ClipAction(() => session.Transpose(clips.At, e.KeyModifiers.HasFlag(KeyModifiers.Shift) ? step * 12 : step));
        }
        else if (e.Key == Key.Delete) ClipAction(() => session.ClearClip(clips.At));
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.D) Duplicate();
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.C)
        {
            copied = session.ReadClip(clips.At); Message("Клип скопирован. Щёлкните по свободному такту и нажмите Ctrl+V.");
        }
        else if (e.KeyModifiers.HasFlag(KeyModifiers.Control) && e.Key == Key.V)
        {
            if (copied == null) Message("Сначала скопируйте клип.");
            else ClipAction(() => session.Place(copied, clips.At, null, true));
        }
        else return false;
        return true;
    }

    static readonly JsonSerializerOptions Snake = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
    async Task ProcessFile(string action, string path, string[] args, Action<string> accept)
    {
        if (job != null) return;
        Stop();
        string temp = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString());
        try
        {
            if (!File.Exists(Backend.Python)) throw new InvalidOperationException("Установите полную сборку Bard Studio с движком Python.");
            job = new();
            parameters.IsEnabled = workspace.IsEnabled = mixer.IsEnabled = library.IsEnabled = generate.IsEnabled = false;
            preview.Content = "Отмена";
            Message(action switch { "transcribe" => "Распознаю ноты и ритм на CPU…", "continue" => "Bard Small пишет продолжение…", "sample" => "Подготавливаю семпл…", _ => "Читаю MIDI…" });
            if (action == "continue") { path = temp + ".bard"; session.Song.Save(path); }
            await Backend.Run(["-m", "bard.workshop", action, path, temp, .. args], job.Token);
            accept(temp);
        }
        catch (OperationCanceledException) { Message("Операция отменена."); }
        catch (Exception ex) { Message(ex.Message); }
        finally
        {
            job?.Dispose(); job = null; preview.Content = "Фрагмент";
            parameters.IsEnabled = workspace.IsEnabled = mixer.IsEnabled = library.IsEnabled = generate.IsEnabled = true;
            File.Delete(temp); File.Delete(temp + ".bard");
        }
    }
    internal async Task ContinueClip(int count)
    {
        var (first, end) = session.Region(clips.At);
        int startTick = first * session.Song.Bar, endTick = end * session.Song.Bar;
        if (session.Part.Notes.Any(n => n.End > endTick && n.Start < endTick + count * session.Song.Bar))
        {
            Message("Следующие такты заняты. Переместите клип на свободное место или в конец трека."); return;
        }
        await ProcessFile("continue", "", [session.Index.ToString(), startTick.ToString(), endTick.ToString(), count.ToString(), Random.Shared.Next().ToString()], file =>
        {
            var notes = JsonSerializer.Deserialize<Tone[]>(File.ReadAllText(file), Snake)!;
            if (notes.Length == 0) throw new InvalidDataException("Добавьте ноты в исходный клип.");
            SnapshotNow("До продолжения");
            session.Place(new(count, notes.Select(n => n with { Start = n.Start - endTick, End = n.End - endTick }).ToArray()), end);
            RememberResult("Продолжение клипа");
            Refresh(); Message($"Продолжение начинается с такта {end + 1}. Ctrl+Z отменит вставку.");
        });
    }
    async Task InsertMidi()
    {
        try
        {
            Stop();
            var path = (await StorageProvider.OpenFilePickerAsync(new() { Title = "Вставить ноты одной партии в текущий такт", AllowMultiple = false, FileTypeFilter = [new("MIDI") { Patterns = ["*.mid", "*.midi"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            var bar = session.Cursor / session.Song.Bar;
            await ProcessFile("midi", path, [], file =>
            {
                var song = Song.Load(file);
                if (song.Tracks.Count != 2) throw new InvalidDataException("Выберите MIDI с одной партией. Для всех дорожек используйте «Импортировать MIDI».");
                int length = (song.Tracks[1].Notes.Max(n => n.End) + song.Bar - 1) / song.Bar;
                session.Place(new(length, song.Tracks[1].Notes.ToArray()), bar, null, true);
                SetView(1); Message($"Ноты вставлены с такта {bar + 1}. Темп проекта сохранён.");
            });
        }
        catch (Exception e) { Message(e.Message); }
    }
    internal Task Import(string f) => ProcessFile("midi", f, [], file =>
    {
        Load(file, Path.GetFileNameWithoutExtension(f)); SetView(1);
        Message($"Импортировано партий — {session.Song.Tracks.Count - 1}. Сохраните проект как .bard.");
    });
    async Task PickSample()
    {
        if (job != null) return;
        try
        {
            var f = (await StorageProvider.OpenFilePickerAsync(new() { Title = "Семпл до 30 секунд", AllowMultiple = false, FileTypeFilter = [new("Аудио") { Patterns = ["*.wav", "*.flac", "*.aif", "*.aiff"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (f != null) await Sample(f);
        }
        catch (Exception ex) { Message(ex.Message); }
    }
    internal Task Sample(string f)
    {
        int ch = session.Index;
        return ProcessFile("sample", f, [], file =>
        {
            var data = JsonSerializer.Deserialize<SampleData>(File.ReadAllText(file), Snake)!;
            foreach (var p in session.Rack(ch).Where(p => p.Instrument)) p.Bypass = true;
            session.StoreRack(ch); session.SetMix(ch, session.Mix(ch) with { Sample = data, Instrument = "sample" });
            LibraryView(); Refresh(); Message("Семпл назначен. Выберите исходную ноту, чтобы настроить высоту.");
        });
    }
    void SampleControls(int ch)
    {
        var sample = session.Mix(ch).Sample;
        var pick = Btn(sample == null ? "+   Загрузить семпл" : "Заменить семпл", async () => await PickSample(), "", "WAV, FLAC, AIFF · до 30 секунд");
        pick.HorizontalAlignment = HorizontalAlignment.Stretch;
        library.Children.Add(pick);
        if (sample == null) return;
        library.Children.Add(new Waveform(sample));
        var use = Btn("", () =>
        {
            foreach (var p in session.Rack(ch).Where(p => p.Instrument)) p.Bypass = true;
            session.StoreRack(ch); session.SetMix(ch, session.Mix(ch) with { Instrument = "sample" }); LibraryView(); Refresh();
        });
        use.Content = Txt(sample.Name, 12, session.Mix(ch).Instrument == "sample" ? Mint : Text);
        use.HorizontalAlignment = HorizontalAlignment.Stretch;
        var root = List(Enumerable.Range(0, 128).Select(Pitch).ToArray(), sample.Root);
        root.IsEnabled = !sample.OneShot;
        root.SelectionChanged += (_, _) =>
        {
            if (root.SelectedIndex >= 0) { session.SetMix(ch, session.Mix(ch) with { Sample = sample with { Root = root.SelectedIndex } }); Refresh(); }
        };
        library.Children.Add(Line("*,Auto", use, Btn("×", () =>
        {
            Stop(); var mix = session.Mix(ch); session.SetMix(ch, mix with { Sample = null, Instrument = mix.Instrument == "sample" ? "auto" : mix.Instrument }); LibraryView(); Refresh();
        }, "plain", "Убрать семпл")));
        library.Children.Add(Line("*,95", Txt("Исходная нота", 12, Muted), root));
    }
    void ProjectMenu(Button anchor)
    {
        if (job != null) return;
        MenuItem Item(string label, Action action)
        {
            var item = new MenuItem { Header = label }; item.Click += (_, _) => action(); return item;
        }
        var menu = new ContextMenu
        {
            ItemsSource = new[]{
            Item("Новый проект",async ()=>{
                Stop();if(session.Dirty&&!await Confirm("Начать новый проект без сохранения правок?"))return;
                displayedTrack=0;versions.Current=null;piano.Layers.Clear();session.Open(Song.Blank());name="Новый проект";SetView(0);
                Message("Нарисуйте мелодию в сетке и откройте «Клипы», чтобы написать продолжение.");
            }),Item("Открыть .bard или MIDI    Ctrl+O",()=>_=Open()),
            Item("Аудио в MIDI…",()=>_=PickAudio43()),
            Item("Стемы из Trainer…",()=>_=PickStemProject()),
            Item("Аудиореференсы",()=>_=References()),
            Item("AI-ассистент",()=>_=AssistantHub()),
            Item("Проекты и дубликаты",()=>_=StorageDialog()),
            Item("Производительность и кэш",()=>_=PerformanceDialog()),
            Item("Стиль сведения",()=>_=ProductionDialog()),
            Item("Стиль аранжировки и закрепление",()=>_=ArrangementDialog()),
            Item("Сравнить и перестроить",()=>_=LearnHooks()),
            Item("Главный мотив",()=>_=HookDialog()),
            Item("Карта повторов",()=>_=ThemeMap()),
            Item("Возврат темы и предпочтения",()=>_=EditComposer()),
            Item("История генераций",()=>_=VersionDialog()),
            Item("Production Director · баланс секций",()=>_=OpenProduction()),
            Item("Neural Producer · анализ звучания",()=>_=OpenProduction(false)),
            Item("Neural Producer · проверить переходы",()=>_=OpenCopilot(producer:true)),
            Item("Подключить стиль .bardstyle…",()=>_=InstallStyle(false)),
            Item("Вернуть стандартный Composer",()=>_=InstallStyle(true)),
            Item("Справка    F1",()=>App.ShowHelp(this)),
            Item("Импортировать MIDI…",()=>_=Open(true)),
            Item("Вставить MIDI в партию…",()=>_=InsertMidi()),
            Item(motion?"Отключить анимации":"Включить анимации",()=>motion=!motion)
        }
        };
        menu.Open(anchor);
    }
}

