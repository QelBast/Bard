using System.Text.Json;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

internal record MixChange(int Index, int? Level, string? Instrument, int? Low, int? High, int? Compression, int? Echo, Knot[]? Curve)
{
    public string Description()
    {
        List<string> labels = [];
        if (Instrument != null) labels.Add(Instrument);
        if (Level != null) labels.Add($"громкость {Level}");
        if (Low != null) labels.Add($"низ {Low:+0;-0;0} дБ");
        if (High != null) labels.Add($"верх {High:+0;-0;0} дБ");
        if (Compression != null) labels.Add($"компрессия {Compression}%");
        if (Echo != null) labels.Add($"эхо {Echo}%");
        if (Curve != null) labels.Add("кривая громкости");
        return string.Join("  ·  ", labels);
    }
}
internal record MixIssue(int First, int Last, string Issue, double Before, double After);
internal record AudioReview(double Before, double After, string Title, MixIssue[] Issues, MixChange[] Changes, int Windows, int Attempts);

public partial class StudioSession
{
    internal void ApplyProduction(AudioReview report)
    {
        if (report.Changes.Length == 0) return;
        var tracks = Song.Tracks.ToList();
        var edit = new Edit(Index, [], [], revision, ++serial, Song.Tracks, tracks, Cursor, Cursor, true) { PreviousMix = new(), NextMix = new() };
        foreach (var x in report.Changes)
        {
            int i = x.Index;
            if (i <= 0 || i >= tracks.Count || Song.Pinned.Contains(i) || Frozen.ContainsKey(i) || Rack(i).Any(p => p.Connected)) throw new InvalidOperationException("Дорожка недоступна для изменений.");
            var m = Mix(i);
            edit.PreviousMix[i] = Song.StudioMix.GetValueOrDefault(i);
            edit.NextMix[i] = m with { Instrument = x.Instrument ?? m.Instrument, Level = x.Level ?? m.Level, Low = x.Low ?? m.Low, High = x.High ?? m.High, Compression = x.Compression ?? m.Compression, Echo = x.Echo ?? m.Echo };
            if (x.Curve != null)
            {
                var curves = new Dictionary<string, Knot[]>(tracks[i].Curves);
                if (curves.TryGetValue("level", out var lane) && lane.Length > 0) throw new InvalidOperationException("Сохраните исходную автоматизацию.");
                curves["level"] = x.Curve;
                tracks[i] = tracks[i] with { Curves = curves };
            }
        }
        Apply(edit, true); past.Push(edit); future.Clear();
    }
}

public partial class MainWindow
{
    internal Window? AudioDialog;
    internal AudioReview? LastReview;
    internal Task? AnalysisTask;
    internal Button? RunAnalysis, ApplyAnalysis;
    string? profile30;
    internal bool AutoDirector;
    internal async Task<AudioReview> DirectProduction(string path, CancellationToken token)
    {
        var folder = Path.Combine(path, "director40");
        string[] options = profile30 == null ? [] : ["--profile", profile30];
        await Backend.Run(["-m", "bard.production40", Path.Combine(path, "track.bard"), folder, .. options], token);
        token.ThrowIfCancellationRequested();
        return JsonSerializer.Deserialize<AudioReview>(File.ReadAllText(Path.Combine(folder, "report.json")), Snake)!;
    }
    internal async Task OpenProduction(bool director = true)
    {
        if (job != null || AudioDialog != null) return;
        Stop();
        var folder = Directory.CreateTempSubdirectory("BardProducer-").FullName;
        string FileAt(string f) => Path.Combine(folder, f);
        var dialog = AudioDialog = new Window { Title = director ? "Production Director" : "Анализ звучания", Width = 820, Height = 660, MinWidth = 740, MinHeight = 580, Background = Ink(Bg), WindowStartupLocation = WindowStartupLocation.CenterOwner };
        CancellationTokenSource? active = null;
        LastReview = null;
        var body = new StackPanel { Spacing = 8 };
        var status = Txt("Проверим слышимые дорожки по два такта. Паузы пропускаются.", 13, Muted);
        var score = Txt("Весь микс", 20, Mint, true);
        var profile = Txt(profile30 == null ? "Стандартный профиль" : profile30 == refPath ? "Смесь аудиореференсов" : Path.GetFileName(profile30), 14, Text, true);
        var names = Txt("Оригинал и предложение", 14, Muted);
        void Listen(string f)
        {
            if (!PlaySound(FileAt(f), 0, 0x20003)) status.Text = "Проверьте устройство вывода звука.";
        }
        var a = Btn("▶  A  Оригинал", () => Listen("a.wav"));
        var b = Btn("▶  B  Вариант", () => Listen("b.wav"));
        var apply = ApplyAnalysis = Btn("Применить", () => dialog.Close(true), "primary");
        Button run = null!, select = null!, clear = null!;
        run = RunAnalysis = Btn("Анализировать", () => { if (active != null) active.Cancel(); else AnalysisTask = Analyze(); }, "primary");
        select = Btn("Загрузить профиль", async () =>
        {
            var path = (await dialog.StorageProvider.OpenFilePickerAsync(new() { AllowMultiple = false, Title = "Профиль Trainer", FileTypeFilter = [new("Bard Producer") { Patterns = ["*.bardproducer", "*.bardref"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path != null) { profile30 = path; Reset(); }
        });
        clear = Btn("Стандартный", () => { profile30 = null; Reset(); }, "plain");
        void Reset()
        {
            PlaySound(null, 0, 0);
            LastReview = null;
            profile.Text = profile30 == null ? "Стандартный профиль" : profile30 == refPath ? "Смесь аудиореференсов" : Path.GetFileName(profile30);
            a.IsEnabled = b.IsEnabled = apply.IsEnabled = false;
            score.Text = "Весь микс";
            names.Text = "Сравнение A/B";
            status.Text = "Проверим слышимые дорожки по два такта. Паузы пропускаются.";
            body.Children.Clear();
            foreach (var (heading, detail) in new[]{
                ("01   Анализ стереорендера","Уровень, динамика, доля низких и высоких частот, ширина стерео."),
                ("02   Подбор звучания",director?"Сравним до шести балансов на участок и свяжем их плавными переходами.":"Сравним тембры, эквализацию, компрессию и локальные изменения громкости."),
                ("03   Проверка результата",director?"Повторный рендер проверит весь трек. Сравните слабый участок A/B перед применением.":"Сравните самый слабый фрагмент до и после. Ctrl+Z отменит все правки.")})
                body.Children.Add(PanelBox(Stack("32,29", Txt(heading, 16, Text, true), Txt(detail, 14, Muted)), new(16, 12)));
        }
        async Task Analyze()
        {
            Reset();
            active = new();
            select.IsEnabled = clear.IsEnabled = false;
            run.Content = "Прервать";
            status.Text = "Идёт рендер и сравнение вариантов…";
            try
            {
                session.ValidateFrozen(true);
                session.Song.Save(FileAt("input.bard"));
                File.WriteAllText(FileAt("routing.json"), JsonSerializer.Serialize(Player.Channels(session)));
                string[] args = profile30 == null ? [] : ["--profile", profile30];
                await Backend.Run(["-m", director ? "bard.production40" : "bard.producer_audio", FileAt("input.bard"), folder, "--routing", FileAt("routing.json"), .. args], active.Token);
                active.Token.ThrowIfCancellationRequested();
                var report = JsonSerializer.Deserialize<AudioReview>(File.ReadAllText(FileAt("report.json")), Snake)!;
                LastReview = report;
                score.Text = $"{report.Before:0.0}  →  {report.After:0.0}   / 100";
                status.Text = $"{report.Title}   ·   Фрагментов {report.Windows}   ·   Проверено вариантов {report.Attempts}";
                var first = report.Issues[0];
                names.Text = $"Такты {first.First}–{first.Last}";
                a.IsEnabled = true;
                b.IsEnabled = apply.IsEnabled = report.Changes.Length > 0;
                body.Children.Clear();
                body.Children.Add(Txt(director ? "По возрастанию исходной оценки     ·     ↑ выше цели     ↓ ниже цели" : "Отклонения от профиля", 14, Muted));
                foreach (var r in report.Issues)
                    body.Children.Add(PanelBox(Line("126,*,145", Txt($"Такты {r.First}–{r.Last}", 14, Text, true), Txt(r.Issue, 14), Txt($"{r.Before:0.0}   →   {r.After:0.0}", 14, Mint, true)), new(13, 10)));
                body.Children.Add(Txt(report.Changes.Length == 0 ? "Улучшение не подтверждено. Проект сохранит исходные настройки." : "Изменения дорожек", 14, Muted));
                foreach (var change in report.Changes)
                    body.Children.Add(PanelBox(Line("148,*", Txt(Ru(session.Song.Tracks[change.Index].Name), 14, Text, true), Txt(change.Description(), 13)), new(13, 9)));
            }
            catch (OperationCanceledException) { status.Text = "Анализ остановлен. Правки не применены."; }
            catch (Exception e) { status.Text = e.Message; Avalonia.Controls.ToolTip.SetTip(status, e.Message); }
            finally { active.Dispose(); active = null; select.IsEnabled = clear.IsEnabled = true; run.Content = "Анализировать"; }
        }
        Reset();
        var automatic = new CheckBox { Content = "Сводить новые треки после генерации до выхода из Studio", IsChecked = AutoDirector, IsVisible = director };
        automatic.IsCheckedChanged += (_, _) => AutoDirector = automatic.IsChecked == true;
        dialog.Content = PanelBox(Stack(director ? "52,52,45,*,48,32,36,50" : "52,52,45,*,48,32,0,50",
            Line("*,Auto", Txt(director ? "Neural Production Director" : "Neural Producer", 24, Text, true), score),
            Line("*,Auto,Auto", profile, select, clear),
            Line("*,Auto", status, run),
            new ScrollViewer { Content = body },
            Line("*,Auto,Auto,Auto", names, a, b, Btn("Стоп", () => PlaySound(null, 0, 0), "plain")),
            Txt(director ? "Сохраняем ручные кривые громкости, закреплённые, замороженные и VST3-дорожки." : "Закреплённые, замороженные и подключённые к VST3 дорожки останутся без изменений.", 13, Muted),
            automatic,
            Line("*,Auto,Auto", Txt("Оценка близости к профилю микса", 13, Mint), Btn("Закрыть", () => dialog.Close(false), "plain"), apply)), new(24), Bg);
        try
        {
            if (await dialog.ShowDialog<bool>(this) && LastReview != null)
            {
                SnapshotNow("До обработки Producer");
                session.ApplyProduction(LastReview);
                displayedTrack = 0; Refresh(); RememberResult(director ? "Production Director" : "Neural Producer · звучание");
                Message("Обработка применена. Ctrl+Z отменит изменения.");
            }
        }
        catch (Exception e) { Message(e.Message); }
        finally
        {
            PlaySound(null, 0, 0); active?.Cancel();
            if (AnalysisTask != null) await AnalysisTask;
            AnalysisTask = null; AudioDialog = null;
            try { Directory.Delete(folder, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }
    }
}
