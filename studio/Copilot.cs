using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Threading;
using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow
{
    internal Copilot? ActivePilot;
    async Task OpenCopilot(int? from = null, int? until = null, Finding? finding = null, Window? owner = null, bool producer = false, string? initial = null)
    {
        if (job != null || ActivePilot != null) return;
        Stop();
        var s = session;
        int start = s.Page * s.Song.Bar, end = Math.Min(s.Song.End, start + s.Bars * s.Song.Bar);
        if (view == 1)
        {
            var (a, b) = s.Region(clips.At);
            start = a * s.Song.Bar; end = b * s.Song.Bar;
        }
        else if (view == 0 && s.Selection.Count > 0)
        {
            start = s.Selection.Min(n => n.Start) / 480 * 480;
            end = (s.Selection.Max(n => n.End) + 479) / 480 * 480;
        }
        var dialog = ActivePilot = new Copilot(session, from ?? start, until ?? end);
        if (!string.IsNullOrWhiteSpace(initial)) dialog.request.Text = initial;
        dialog.BeforeApply = () => SnapshotNow("До правки AI");
        if (finding != null) dialog.SelectFinding(finding);
        if (producer) dialog.Opened += async (_, _) => await dialog.Analyze(true);
        try
        {
            if (await dialog.ShowDialog<bool>(owner ?? this))
            {
                RememberResult(dialog.Result?.Response.Parts[0].Actions.Contains("producer") == true ? "Neural Producer" : "AI Copilot");
                displayedTrack = 0;
                Refresh();
                Message(dialog.MemoryWarning ?? "Вариант применён. Ctrl+Z вернёт исходный фрагмент.");
            }
        }
        finally { ActivePilot = null; }
    }

    internal sealed partial class Copilot : Window
    {
        internal Taste taste = new();
        internal string? MemoryWarning;
        internal readonly CheckBox remember = new() { Content = "Запомнить выбор", FontSize = 13 };
        readonly StudioSession source;
        readonly ComboBox part;
        internal readonly ComboBox sessionGenre = List(Recipe.Genres, 2);
        internal readonly CheckBox musician = new() { Content = "Сессионный музыкант", FontSize = 14 };
        internal readonly CheckBox ensemble = new() { Content = "Ансамбль", FontSize = 14 };
        bool SessionMode => musician.IsChecked == true;
        internal readonly TextBox first = new(), last = new();
        internal readonly TextBox request = new()
        {
            Height = 68,
            TextWrapping = TextWrapping.Wrap,
            AcceptsReturn = true,
            MaxLength = 600,
            PlaceholderText = "Например, выдвини мелодию на первый план, а бас сделай чуть плотнее"
        };
        readonly Button reject, generate, accept, stop, solo;
        readonly TextBlock status = Txt("", 13, Muted), summary = Txt("", 12, Mint, true);
        readonly Grid inputs;
        readonly StackPanel rows = new() { Spacing = 6 };
        readonly List<Button> choices = [];
        readonly List<Roll> rolls = [];
        readonly Player player = new();
        readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromMilliseconds(33) };
        CancellationTokenSource? work;
        StudioSession? listening;
        bool isolated, closed;
        int selected = -1;
        internal Proposal? Result;
        internal bool Busy => work != null;
        internal string Status => status.Text ?? "";
        internal bool Silent;
        internal int PreviewPosition => listening?.Cursor ?? -1;
        internal int Peak => player.Peak;
        internal bool Playing => player.Playing;
        public Copilot(StudioSession session, int start, int end)
        {
            source = session;
            Title = "Bard Studio · AI Copilot";
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            Width = 890; Height = 674; MinWidth = 840; MinHeight = 555;
            part = List(source.Song.Tracks.Skip(1).Select((t, i) => $"{i + 1:00}   {Ru(t.Name)}").ToArray(), source.Index - 1);
            first.Text = BarPosition(start, false); last.Text = BarPosition(end, true);
            ToolTip.SetTip(first, "Номер такта или такт и доля, например 5.2");
            ToolTip.SetTip(last, "Последний такт или доля включительно, например 8.3");
            var header = Line("*,Auto", Row(BrandMark(), Txt("AI Copilot", 22, Text, true)), Row(musician, Btn("Анализ трека", () => _ = Analyze()), Btn("Мои предпочтения", () => _ = ShowTaste())));
            var range = Line("*,90,90,Auto", Field("Партия", part), Field("С такта", first), Field("По такт", last),
                new Border { VerticalAlignment = VerticalAlignment.Bottom, Padding = new(4, 0, 0, 9), Child = Txt("Такты или такт и доля", 12, Muted) });
            Button Suggest(string label, string words) => Btn(label, () => { request.Text = words; request.Focus(); request.CaretIndex = words.Length; }, "plain");
            var tips = Row(Suggest("Развить тему", "Развей тему перед дропом"), Suggest("Контрмелодия", "Добавь контрмелодию"),
                Suggest("Заполнить паузы", "Заполни пустые такты"), Suggest("Группа", "Бас сделай чуть плотнее, а мелодию мягче"), Suggest("Как обычно", "Сделай как обычно"));
            var sessionTitle = Txt("Neural Session Musician", 17, Mint, true);
            var hint = Txt("Выберите 1–32 полных такта. Изменятся только ноты выбранной партии.", 13, Muted);
            var sessionPanel = Stack("32,*,32", Line("*,Auto", sessionTitle, ensemble),
                Line("168,*", Field("Жанр", sessionGenre), Txt("Три исполнения с учётом соседних партий", 14, Text)),
                hint);
            ensemble.IsCheckedChanged += (_, _) =>
            {
                bool group = ensemble.IsChecked == true;
                sessionTitle.Text = group ? "Neural Ensemble" : "Neural Session Musician";
                hint.Text = group ? "Выбранная партия останется без изменений. Подберём к ней 2–3 партии." : "Выберите 1–32 полных такта. Изменятся только ноты выбранной партии.";
                InvalidateChoices();
            };
            sessionPanel.IsVisible = false;
            inputs = Stack("62,*", range, new Grid { Children = { Stack("82,37", request, tips), sessionPanel } });
            musician.IsCheckedChanged += (_, _) =>
            {
                sessionPanel.IsVisible = SessionMode;
                if (SessionMode)
                {
                    try
                    {
                        var a = Parse(first, false); var b = Parse(last, true);
                        first.Text = (a / 1920 + 1).ToString();
                        last.Text = ((b + 1919) / 1920).ToString();
                    }
                    catch (InvalidOperationException) { }
                }
                request.IsVisible = tips.IsVisible = remember.IsVisible = !SessionMode;
                InvalidateChoices();
            };
            sessionGenre.SelectionChanged += (_, _) => InvalidateChoices();
            generate = Btn("Создать варианты", async () => await Generate(), "primary");
            generate.Width = 166;
            stop = Btn("■  Стоп", StopAudio, "", "Остановить прослушивание");
            solo = Btn("Весь микс", () =>
            {
                isolated = !isolated;
                ChangeMode();
            }, "", "Весь микс или только эта партия");
            stop.IsEnabled = solo.IsEnabled = false;
            ToolTip.SetTip(remember, "После применения сохранить приёмы и силу правки для каждой роли на этом компьютере.");
            var comparison = Line("*,Auto", summary, Row(remember, solo, stop));
            accept = Btn("Применить", ApplyChoice, "primary");
            accept.IsEnabled = false;
            reject = Btn("Отклонить", RejectChoice, "", "Понизить приоритет варианта в похожих запросах");
            var footer = Line("*,Auto", status, Row(reject, Btn("Отмена", () => Close(false), "plain"), accept));
            Content = PanelBox(Stack("42,181,46,*,52", header,
                Line("*,Auto", inputs, new Border { Padding = new(4, 54, 0, 0), Child = generate }), comparison,
                new ScrollViewer { Content = rows }, footer), new(22, 12, 22, 10), Bg);
            part.SelectionChanged += (_, _) => InvalidateChoices();
            foreach (var box in new[] { request, first, last }) box.TextChanged += (_, _) => { if (work == null) InvalidateChoices(); };
            AddHandler(KeyDownEvent, HandleShortcut, Avalonia.Interactivity.RoutingStrategies.Tunnel);
            timer.Tick += (_, _) => Poll();
            Closed += (_, _) => { closed = true; work?.Cancel(); StopAudio(); };
            InvalidateChoices();
        }
        async Task ShowTaste()
        {
            StopAudio();
            var dialog = new Window { Title = "Мои предпочтения", Width = 560, Height = 400, Background = Ink(Bg), WindowStartupLocation = WindowStartupLocation.CenterOwner };
            var list = new StackPanel { Spacing = 10 };
            var feedback = taste.Feedback;
            var toggle = new CheckBox { Content = "Учиться на применениях и явных отказах", IsChecked = feedback.Enabled, IsEnabled = !feedback.Damaged };
            var counts = Txt(feedback.Damaged ? "Не удалось прочитать оценки. Сбросьте память." : $"Оценки партий     +{feedback.Positive}     −{feedback.Negative}    ·    Влияют на порядок вариантов", 12, Mint);
            toggle.Click += (_, _) =>
            {
                try { feedback.Enable(toggle.IsChecked == true); }
                catch (Exception) { toggle.IsChecked = feedback.Enabled; counts.Text = "Не удалось сохранить настройку."; }
            };
            list.Children.Add(toggle); list.Children.Add(counts);
            list.Children.Add(Txt(taste.Error ?? "Чтобы повторить приёмы, напишите «бас как обычно».", 13, Muted));
            if (taste.Entries.Count == 0) list.Children.Add(Txt("После выбора варианта отметьте «Запомнить выбор»."));
            foreach (var (key, pref) in taste.Entries)
            {
                var label = key switch { "bass" => "Бас", "lead" => "Мелодия", "drums" => "Ударные", "arp" => "Арпеджио", "chords" => "Аккорды", "inner" => "Внутр. голос", "counter" => "Контрмелодия", "pad" => "Атмосфера", "unknown" => "Другие", _ => Ru(char.ToUpperInvariant(key[0]) + key[1..]) };
                var detail = Txt(pref.Label);
                detail.TextWrapping = TextWrapping.Wrap;
                list.Children.Add(Line("130,*", Txt(label, 13, Mint, true), detail));
            }
            var reset = Btn("Сбросить память", () => { });
            reset.Click += (_, _) =>
            {
                if (reset.Content?.ToString() != "Подтвердить сброс") { reset.Content = "Подтвердить сброс"; return; }
                try { taste.Reset(); dialog.Close(); } catch (Exception) { reset.Content = "Не удалось сбросить"; }
            };
            dialog.Content = PanelBox(Stack("52,*,46", Txt("Мои предпочтения", 22, Text, true), new ScrollViewer { Content = list }, Line("Auto,*,Auto", reset, new Border(), Btn("Готово", () => dialog.Close(), "primary"))), new(22), Bg);
            await dialog.ShowDialog(this);
        }
        internal void Poll()
        {
            if (listening == null || Result == null) return;
            player.Tick(listening);
            if (!player.Playing)
            {
                var error = player.Error; StopAudio();
                Notice(error ?? "Прослушивание завершено."); return;
            }
            if (selected >= 0)
            {
                var roll = rolls[selected];
                roll.Progress = (listening.Cursor - Result.First) / (double)(Result.End - Result.First);
                roll.InvalidateVisual();
            }
        }
        internal static Control BrandMark()
        {
            var logo = Row();
            logo.Spacing = 3;
            foreach (int h in new[] { 12, 23, 16, 28, 14 }) logo.Children.Add(new Border { Width = 4, Height = h, CornerRadius = new(2), Background = Ink(h == 28 ? Accent : Mint), VerticalAlignment = VerticalAlignment.Center });
            return logo;
        }
        static string BarPosition(int tick, bool right)
        {
            int beat = right ? (tick - 1) / 480 : tick / 480;
            return (beat / 4 + 1).ToString() + (beat % 4 == (right ? 3 : 0) ? "" : "." + (beat % 4 + 1));
        }
        int Parse(TextBox box, bool right)
        {
            var values = (box.Text ?? "").Trim().Replace(',', '.').Split('.');
            int beat = right ? 4 : 1;
            if (values.Length > 2 || !int.TryParse(values[0], out int bar) || bar < 1 || bar > source.Length ||
                values.Length == 2 && (!int.TryParse(values[1], out beat) || beat < 1 || beat > 4))
                throw new InvalidOperationException($"Укажите такт от 1 до {source.Length} и долю от 1 до 4.");
            return (bar - 1) * 1920 + (beat - (right ? 0 : 1)) * 480;
        }
        void Notice(string text)
        {
            status.Text = text;
            ToolTip.SetTip(status, text);
        }
        void InvalidateChoices()
        {
            if (work != null) return;
            StopAudio(); selected = -1; Result = null; choices.Clear(); rolls.Clear(); rows.Children.Clear();
            reject.IsEnabled = solo.IsEnabled = accept.IsEnabled = false;
            remember.IsVisible = !SessionMode;
            rejected.Clear();
            accept.Content = "Применить"; generate.Content = "Создать варианты";
            summary.Text = "Выделенный фрагмент";
            Notice("Правки появятся в проекте только после применения.");
            try
            {
                int a = Parse(first, false), b = Parse(last, true);
                if (b <= a || part.SelectedIndex < 0) return;
                var notes = source.Song.Tracks[part.SelectedIndex + 1].Notes.Where(n => n.Start >= a && n.End <= b).ToArray();
                rows.Children.Add(new Roll(notes, a, b, Hue(part.SelectedIndex + 1), notes) { Height = 116 });
                rows.Children.Add(Txt($"Целых нот — {notes.Length}. Ноты на стыках останутся без изменений.", 12, Muted));
            }
            catch (InvalidOperationException e) { Notice(e.Message); }
        }
        internal async Task Generate()
        {
            if (work != null) { work.Cancel(); return; }
            InvalidateChoices();
            try
            {
                int start = Parse(first, false), end = Parse(last, true);
                if (end <= start) throw new InvalidOperationException("Конец фрагмента должен быть позже начала.");
                if (!SessionMode && string.IsNullOrWhiteSpace(request.Text)) throw new InvalidOperationException("Опишите правку или выберите подсказку.");
                if (part.SelectedIndex < 0) throw new InvalidOperationException("Выберите партию.");
                work = new(); musician.IsEnabled = inputs.IsEnabled = false; generate.Content = "Остановить";
                Notice("Подбираю варианты для сравнения…");
                var result = await Proposal.Generate(source, part.SelectedIndex + 1, start, end, request.Text ?? "", work.Token, taste, SessionMode ? Recipe.Genres[sessionGenre.SelectedIndex] : null, SessionMode && ensemble.IsChecked == true);
                if (closed || work.IsCancellationRequested) return;
                Result = result; ShowChoices(result);
            }
            catch (OperationCanceledException) { Notice("Генерация остановлена. Исходные ноты сохранены."); }
            catch (Exception e) { Notice(e.Message.Replace("ValueError: ", "")); }
            finally
            {
                work?.Dispose(); work = null; musician.IsEnabled = inputs.IsEnabled = true;
                generate.Content = Result == null ? "Создать варианты" : "Ещё варианты";
            }
        }
        void ShowChoices(Proposal result)
        {
            rows.Children.Clear(); solo.IsEnabled = true;
            if (result.Response.Parts[0].Actions.Contains("producer")) remember.IsVisible = false;
            summary.Text = result.Response.Parts[0].Actions.Contains("producer") ? "Neural Producer   /   Оценка из 100" : SessionMode ? "Три исполнения" : (result.Response.Neural ? "Bard Small" : "MIDI") + "   /   " + $"Партий в сравнении   {result.Response.Parts.Length}";
            foreach (var plan in result.Response.Parts)
            {
                var name = Ru(source.Song.Tracks[plan.Index].Name);
                var line = Line("190,*", Txt($"{plan.Index:00}    {name}", 13, Mint, true), Txt(plan.Summary, 13, Text));
                ToolTip.SetTip(line, name + " · " + plan.Summary);
                rows.Children.Add(line);
            }
            ToolTip.SetTip(summary, summary.Text);
            var all = result.Notes.SelectMany(n => n).ToArray();
            for (int i = 0; i < result.Notes.Count; i++)
            {
                int id = i;
                var notes = result.Notes[i];
                var hue = i switch { 0 => Muted, 1 => Mint, 2 => Accent, _ => "#BCA8FF" };
                var roll = new Roll(notes, result.First, result.End, hue, all) { Height = 43 };
                rolls.Add(roll);
                var label = i == 0 ? "Исходник" : $"{i}   {result.Response.Variants[i - 1].Name}";
                var b = Btn("", () => Listen(id), "", label + " · прослушать с начала");
                b.Content = Line("22,126,*,135", Txt("▶", 14, hue), Txt(label, 14, hue, true), roll,
                    Txt(notes.Length == 0 ? "Пауза" : $"Нот {notes.Length}    ·    Сила {notes.Average(n => n.Velocity):0}", 12, Muted));
                b.HorizontalAlignment = HorizontalAlignment.Stretch; b.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                b.Padding = new(13, 3); b.Height = 51;
                choices.Add(b); rows.Children.Add(b);
            }
            Notice(result.Response.Counter ? "Новый голос будет на отдельной дорожке. Выберите вариант." : "0–3 для сравнения, пробел для остановки.");
            request.IsEnabled = true;
            stop.Focusable = true;
            choices[0].Focus();
        }
        void ChangeMode()
        {
            solo.Content = isolated ? "Соло" : "Весь микс";
            if (player.Playing && selected >= 0) Listen(selected);
        }
        internal void Listen(int choice)
        {
            if (rejected.Contains(choice) || work != null || Result == null || choice < 0 || choice >= Result.Choices.Count) return;
            try
            {
                var take = Result.Audition(choice, isolated);
                player.AuditionRange = [Result.First, Result.End];
                if (player.Playing) player.Compare(take, Result.Targets);
                else player.Start(take, true, Silent);
                listening = take; selected = choice;
                for (int i = 0; i < choices.Count; i++)
                {
                    choices[i].Background = Ink(i == selected ? "#364448" : SurfaceColor);
                    choices[i].BorderBrush = Ink(i == selected ? Mint : Edge); choices[i].BorderThickness = new(1);
                    rolls[i].Progress = -1; rolls[i].InvalidateVisual();
                }
                stop.IsEnabled = true; reject.IsEnabled = accept.IsEnabled = choice > 0;
                accept.Content = choice == 0 ? "Применить" : $"Применить {choice}";
                Notice(choice == 0 ? "Исходный фрагмент. Фрагмент повторяется." : Result.Response.Counter ? "Будет добавлена новая дорожка контрмелодии." : "Все показанные правки применятся вместе.");
                timer.Start();
            }
            catch (Exception e) { StopAudio(); Notice(e.Message); }
        }
        internal void StopAudio()
        {
            timer.Stop(); player.Stop(); listening = null; stop.IsEnabled = false;
            foreach (var roll in rolls) { roll.Progress = -1; roll.InvalidateVisual(); }
        }
        readonly HashSet<int> rejected = [];
        internal void RejectChoice()
        {
            if (Result == null || selected < 1) return;
            StopAudio();
            try { taste.Feedback.Vote(Result.Response, selected, false); }
            catch (Exception) { Notice("Не удалось сохранить оценку."); return; }
            rejected.Add(selected); choices[selected].IsEnabled = false;
            selected = -1; reject.IsEnabled = accept.IsEnabled = false; accept.Content = "Применить";
            Notice(taste.Feedback.Enabled ? "Оценка учтена. Можно создать ещё варианты." : "Вариант отклонён. Обучение выключено.");
        }
        internal Action? BeforeApply;
        internal void ApplyChoice()
        {
            if (Result == null || selected < 1) return;
            StopAudio();
            try { BeforeApply?.Invoke(); Result.Accept(selected); } catch (Exception e) { Notice(e.Message); return; }
            try { taste.Feedback.Vote(Result.Response, selected, true); }
            catch (Exception) { MemoryWarning = "Вариант применён, оценка не сохранилась."; }
            if (!SessionMode && !Result.Response.Parts[0].Actions.Contains("producer") && remember.IsChecked == true)
            {
                try { taste.Remember(Result.Response, selected); }
                catch (Exception) { MemoryWarning = "Правки применены, но сохранить предпочтения не удалось."; }
            }
            Close(true);
        }
        void HandleShortcut(object? sender, KeyEventArgs e)
        {
            if (e.Key == Key.Escape) { Close(false); e.Handled = true; return; }
            if (e.Handled || e.Source is TextBox || Result == null) return;
            if (e.Key >= Key.D0 && e.Key <= Key.D3) Listen((int)e.Key - (int)Key.D0);
            else if (e.Key == Key.Space)
            {
                if (player.Playing) StopAudio(); else Listen(Math.Max(selected, 0));
            }
            else return;
            e.Handled = true;
        }
    }
    sealed class Roll(Tone[] notes, int start, int end, string hue, Tone[] range) : Control
    {
        readonly int low = range.Select(n => n.Pitch).DefaultIfEmpty(60).Min();
        readonly int high = range.Select(n => n.Pitch).DefaultIfEmpty(60).Max();
        public double Progress = -1;
        public override void Render(DrawingContext c)
        {
            double w = Bounds.Width, h = Bounds.Height;
            if (w <= 0 || h < 10) return;
            double X(int tick) => (tick - start) * w / (end - start);
            Box(c, Bg, 0, 0, w, h, 4);
            int skip = 1920 * Math.Max(1, (int)Math.Ceiling((end - start) / (1920 * 32d)));
            for (int t = (start / skip + 1) * skip; t < end; t += skip) Box(c, Edge, X(t), 0, 1, h);
            foreach (var n in notes)
            {
                double y = high == low ? h / 2 - 2 : 4 + (high - n.Pitch) * (h - 12) / (high - low);
                Box(c, hue, X(n.Start), y, Math.Max(1.6, X(n.End) - X(n.Start) - 1), 4, 1.5);
            }
            if (Progress >= 0) Box(c, Text, Progress * w, 0, 1.5, h);
        }
    }
}
