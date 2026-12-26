using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Threading;
using static BardStudio.Palette;

namespace BardStudio;

internal record NeuralScore(double Expression, double Development, double Interaction, double[] Vector, double Adjustment, Dictionary<string, double[]> Decisions, double PairAdjustment, Dictionary<string, double[]> Effects);
internal record DirectorScore(double Total, int Conflicts, Dictionary<string, double> Components, double? Style, NeuralScore Neural);
internal record RevisionStep(string Metric, int Notes, bool Accepted, double Before, double After);
internal record DirectorTake(int Seed, DirectorScore Before, DirectorScore Final, RevisionStep[] Edits, int PeakBar = 0);
internal record Shortlist(int RatingsUsed, int PairsUsed, string Priority, DirectorTake[] Candidates, DirectorTake[] Finalists);

public partial class MainWindow
{
    internal DirectorDialog? Director;
    internal async Task OpenDirector()
    {
        if (job != null || Director != null) return;
        Stop(); StopPreview();
        try
        {
            if (promptApplied != prompt.Text) ParsePrompt();
            if (promptApplied != prompt.Text) return;
            var r = LockedRecipe(Read());
            var dialog = Director = new DirectorDialog(this, r);
            var picked = await dialog.ShowDialog<string?>(this);
            if (picked == null) return;
            SnapshotNow("До Director");
            var parent = versions.Current;
            Snapshot? chosen = null;
            for (int rank = 1; rank <= 3; rank++)
            {
                var file = Path.Combine(dialog.Folder, $"rank-{rank}", "track.bard");
                versions.Current = parent;
                var v = versions.Save(Song.Load(file), $"{genre.SelectedItem} · {dialog.Result!.Finalists[rank - 1].Seed}", "Director · №" + rank, true);
                if (Path.GetFullPath(file) == Path.GetFullPath(picked)) chosen = v;
            }
            Load(picked, $"{genre.SelectedItem}  ·  {dialog.ChosenSeed}");
            versions.Current = chosen;
            Message("Открыт проект Neural Arrangement Director. Остальные варианты сохранены в " + dialog.Folder);
        }
        catch (Exception ex) { Message(ex.Message); }
        finally { Director = null; ComposerCaption(); }
    }

    internal sealed partial class DirectorDialog : Window
    {
        readonly MainWindow studio;
        readonly Recipe recipe;
        readonly ComboBox arc = List(["Нарастание", "Волны", "Диалог", "Классика"], 0);
        readonly ComboBox focus = List(["Баланс", "Мелодия и тема", "Танцевальный ритм"], 0);
        readonly ComboBox count = List(["4 варианта", "6 вариантов", "8 вариантов"], 0);
        readonly ComboBox from = List(["Первый дроп", "Припев", "Куплет", "Весь трек"], 0);
        readonly Button start, open, stop, folder, reset, compare;
        readonly StackPanel rows = new() { Spacing = 7 };
        readonly TextBlock status = Txt("", 13, Muted), caption = Txt("План работы", 15, Text, true);
        readonly Player audio = new();
        readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromMilliseconds(160) };
        readonly List<Button> buttons = [];
        readonly List<TextBlock> numbers = [];
        readonly List<Button> ratings = [];
        readonly TextBlock voteLabel = Txt("", 14, Text, true);
        readonly Button countLabel;
        readonly CheckBox personalize = new() { Content = "Учитывать оценки", IsChecked = true };
        internal readonly ListenerRatings Votes;
        string[] ids = [];
        CancellationTokenSource? work;
        StudioSession? playing;
        Song[] songs = [];
        int selected;
        bool closed;
        internal bool Silent;
        internal int Peak => audio.Peak;
        internal string Status => status.Text ?? "";
        internal string Folder { get; private set; } = "";
        internal Shortlist? Result;
        internal int ChosenSeed => Result!.Finalists[selected].Seed;
        string FileAt(int i) => Path.Combine(Folder, $"rank-{i + 1}", "track.bard");
        static string Metric(string k) => k switch
        {
            "harmony" => "Гармония",
            "motifs" => "Тема",
            "rhythm" => "Ритм",
            "contour" => "Мелодия",
            "bass_kick" => "Бас и бочка",
            "contrast" => "Контраст",
            "coverage" => "Заполнение",
            "conflicts" => "Конфликты",
            _ => k
        };
        public DirectorDialog(MainWindow owner, Recipe plan)
        {
            studio = owner; recipe = plan;
            Title = "Bard Studio · Neural Arrangement Director"; Width = 930; Height = 620; MinWidth = 818; MinHeight = 585;
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            Background = Ink(Bg);
            var title = Line("*,Auto", Row(Copilot.BrandMark(), Txt("Neural Arrangement Director", 23, Text, true)), Txt("Три финалиста    /    CPU    ·    F1", 13, Mint, true));
            var spec = Txt($"{studio.genre.SelectedItem}    ·    {plan.Tempo} BPM    ·    {Recipe.Keys[plan.Key]} {studio.mode.SelectedItem}    ·    {plan.Bars} тактов    ·    {studio.styles.Current?.Name ?? "Без профиля"}", 13, Muted);
            start = Btn("Создать варианты", async () => await Run(), "primary");
            start.Width = 178;
            var controls = Line("*,*,134,139,Auto", Field("Динамика", arc), Field("Приоритет", focus), Field("Сгенерировать", count), Field("Прослушивание", from), new Border { Padding = new(0, 19, 0, 0), Child = start });
            open = Btn("Открыть проект", Accept, "primary");
            stop = Btn("■  Стоп", () => { StopListening(); Notice($"Вариант {selected + 1} · Прослушивание остановлено."); });
            folder = Btn("Папка проектов", () =>
            {
                try { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(Folder) { UseShellExecute = true }); }
                catch (Exception ex) { Notice(ex.Message); }
            }, "plain");
            folder.IsEnabled = open.IsEnabled = stop.IsEnabled = false;
            var footer = Line("*,Auto", status, Row(Btn("Закрыть", () => Close(), "plain"), open));
            Pairs = new PairLibrary(owner.styleFile + ".pairs");
            compare = Btn("Сравнить A/B", async () => await ComparePairs(), "", "Сравнить финалистов без подсказок рейтинга"); compare.Foreground = Ink(Mint); compare.IsEnabled = false;
            Votes = new ListenerRatings(owner.styleFile + ".ratings");
            for (int n = 1; n <= 5; n++)
            {
                int stars = n;
                var b = Btn(n.ToString(), () => Rate(stars), "", $"Оценить на {n} из 5. Повторное нажатие снимает оценку.");
                b.Width = 38; b.Padding = new(0); b.HorizontalContentAlignment = HorizontalAlignment.Center;
                ratings.Add(b);
            }
            ToolTip.SetTip(personalize, "Учитывать оценки в Personal Composer и при отборе. Текущий порядок не изменится.");
            reset = Btn("Сбросить", async () =>
            {
                if (!await studio.Confirm("Удалить оценки и сравнения A/B?", this)) return;
                try { File.Delete(Votes.FileName); File.Delete(Pairs.FileName); UpdateVotes(); }
                catch (Exception e) { Notice(e.Message); }
            }, "plain", "Удалить оценки и сравнения пользователя");
            countLabel = Btn("", async () => await ShowHistory(), "plain", "Как различались выбранные варианты");
            countLabel.Padding = new(4, 0); countLabel.Foreground = Ink(Mint);
            var feedback = Line("Auto,Auto,*,Auto,Auto", voteLabel, Row(ratings.ToArray()), countLabel, reset, personalize);
            UpdateVotes();
            Content = PanelBox(Stack("42,30,66,46,*,46,50", title, spec, controls, Line("*,Auto", caption, Row(compare, folder, stop)),
                new ScrollViewer { Content = rows }, feedback, footer), new(23, 12), Bg);
            Intro();
            timer.Tick += (_, _) => Poll();
            Closed += (_, _) => { closed = true; work?.Cancel(); StopListening(); timer.Stop(); };
            from.SelectionChanged += (_, _) => { if (playing != null) Listen(selected); };
        }
        void Intro()
        {
            rows.Children.Clear();
            void Step(string n, string label, string text)
            {
                rows.Children.Add(PanelBox(Line("44,*", Txt(n, 19, Mint, true), Stack("27,30", Txt(label, 15, Text, true), Txt(text, 13, Muted))), new(18, 12)));
            }
            Step("01", "Спланировать композицию", "Bard выберет порядок секций, длину фраз, гармонию и развитие темы.");
            Step("02", "Сравнить и доработать", "Neural Critic оценит выразительность, развитие и взаимодействие партий. Bard проверит правки.");
            Step("03", "Сохранить три проекта", "Прослушайте финалистов и откройте любой из них. MIDI и отдельные партии сохранятся рядом.");
            Notice($"Начальный сид {recipe.Seed}. Текущий проект не изменится до выбора.");
        }
        void Notice(string text) { status.Text = text; ToolTip.SetTip(status, text); }
        internal async Task Run()
        {
            if (work != null) { work.Cancel(); return; }
            StopListening();
            int total = 4 + 2 * count.SelectedIndex;
            var first = recipe.Seed;
            if (Result != null) first = Random.Shared.Next(0, 99999991);
            if (first > 100000000 - total) { Notice("Уменьшите номер варианта для серии."); return; }
            string priority = new[] { "balanced", "theme", "dance" }[focus.SelectedIndex];
            var root = Path.Combine(Backend.Root, "runs", "studio", "Director-" + DateTime.Now.ToString("yyyyMMdd-HHmmss") + "-" + Guid.NewGuid().ToString("N")[..6]);
            work = new();
            open.IsEnabled = arc.IsEnabled = focus.IsEnabled = count.IsEnabled = folder.IsEnabled = false;
            compare.IsEnabled = reset.IsEnabled = personalize.IsEnabled = rows.IsEnabled = false; foreach (var b in ratings) b.IsEnabled = false; start.Content = "Остановить";
            workingFolder = root;
            Notice("Загружаю модели…"); timer.Start();
            try
            {
                List<string> extra = ["--arc", new[] { "climb", "waves", "dialogue", "classic" }[arc.SelectedIndex], "--director", priority, "--candidates", total.ToString()];
                if (personalize.IsChecked == true && Votes.Read().Count > 0)
                    extra.AddRange(["--ratings", Votes.FileName]);
                if (personalize.IsChecked == true && Pairs.Read().Count > 0) extra.AddRange(["--pairs", Pairs.FileName]);
                await studio.CreateTrack(recipe with { Seed = first }, root, work.Token, extra.ToArray());
                if (closed || work.IsCancellationRequested) return;
                var report = JsonSerializer.Deserialize<Shortlist>(File.ReadAllText(Path.Combine(root, "director.json")), Taste.Options)!;
                if (report.Finalists.Length != 3) throw new InvalidDataException("Не удалось собрать варианты.");
                var projects = Enumerable.Range(1, 3).Select(n => Song.Load(Path.Combine(root, $"rank-{n}", "track.bard"))).ToArray();
                ids = Enumerable.Range(1, 3).Select(n => ListenerRatings.Id(Path.Combine(root, $"rank-{n}", "track.bard"))).ToArray();
                Result = report; Folder = root; songs = projects; selected = 0; ShowResults();
            }
            catch (OperationCanceledException) { Notice("Создание остановлено. Текущий проект не изменён."); }
            catch (Exception e) { Notice(e.Message); }
            finally
            {
                timer.Stop(); work.Dispose(); work = null; personalize.IsEnabled = rows.IsEnabled = arc.IsEnabled = focus.IsEnabled = count.IsEnabled = true;
                UpdateVotes(); compare.IsEnabled = open.IsEnabled = folder.IsEnabled = Result != null; start.Content = Result == null ? "Создать варианты" : "Ещё варианты";
            }
        }
        string workingFolder = "";
        internal void Poll()
        {
            if (work != null)
            {
                try { var f = Path.Combine(workingFolder, "progress.txt"); if (File.Exists(f)) Notice(File.ReadAllText(f)); } catch (IOException) { }
                return;
            }
            if (playing == null) return;
            audio.Tick(playing);
            if (!audio.Playing) { var error = audio.Error; StopListening(); Notice(error ?? "Прослушивание завершено."); return; }
            Notice($"Вариант {selected + 1}    ·    Такт {playing.Cursor / playing.Song.Bar + 1} из {recipe.Bars}    ·    Сид {ChosenSeed}");
        }
        void ShowResults()
        {
            rows.Children.Clear(); buttons.Clear(); numbers.Clear();
            var report = Result!;
            caption.Text = $"Лучшие из {report.Candidates.Length}   /   " + (report.Priority switch { "theme" => "Мелодия и тема", "dance" => "Танцевальный ритм", _ => "Баланс" });
            for (int i = 0; i < 3; i++)
            {
                var take = report.Finalists[i];
                var s = songs[i];
                var marks = s.Markers().ToArray();
                var strip = new Grid { ColumnSpacing = 2, Height = 25 };
                for (int j = 0; j < marks.Length; j++)
                {
                    var (tick, label) = marks[j];
                    var length = ((j + 1 < marks.Length ? marks[j + 1].Tick : s.End) - tick) / s.Bar;
                    strip.ColumnDefinitions.Add(new ColumnDefinition(length, GridUnitType.Star));
                    var color = label switch { "Drop" => Accent, "Chorus" => Mint, "Verse" => "#92BFFC", "Build" => "#C7ADFF", _ => Muted };
                    var cell = new Border
                    {
                        CornerRadius = new(3),
                        Background = Ink(Fade(color, "30")),
                        Padding = new(4, 0),
                        Child = Txt(Ru(label), 11, color, true),
                        ClipToBounds = true
                    };
                    var sectionName = Ru(label);
                    if (take.PeakBar == tick / s.Bar + 1)
                    {
                        cell.Background = Ink(Fade(Accent, "60"));
                        sectionName = "★ " + sectionName;
                    }
                    var text = (TextBlock)cell.Child; text.Text = sectionName;
                    text.Measure(Size.Infinity);
                    double full = text.DesiredSize.Width + 9;
                    cell.SizeChanged += (_, e) =>
                    {
                        var width = e.NewSize.Width;
                        text.Text = width >= full + 3 ? sectionName : width >= 36 ? sectionName[..Math.Min(3, sectionName.Length)] + "." : width >= 19 ? sectionName[..1] : "";
                    };
                    ToolTip.SetTip(cell, $"{sectionName} · такты {tick / s.Bar + 1}–{tick / s.Bar + length}");
                    Grid.SetColumn(cell, j); strip.Children.Add(cell);
                }
                var accepted = take.Edits.Where(x => x.Accepted).ToList();
                string changes = accepted.Count == 0 ? "Исходная версия" : string.Join("   ·   ", accepted.Select(e => $"{Metric(e.Metric)} × {e.Notes}"));
                numbers.Add(Txt($"▶   № {i + 1}", 16, Text, true));
                var title = Line("97,113,*,Auto", numbers[i], Txt($"Сид {take.Seed}", 13, Muted), Txt(changes, 13, Text),
                    Txt($"{take.Before.Total:0.00}  →  {take.Final.Total:0.00}", 16, Accent, true));
                var stats = string.Join("    ", take.Final.Components.Select(x => $"{Metric(x.Key)} {100 * x.Value:0}"));
                var nn = take.Final.Neural;
                var bonus = report.RatingsUsed + report.PairsUsed == 0 ? "" : $"     Ваш вкус {nn.Adjustment:+0.00;-0.00;0}";
                var detail = Txt($"Neural Critic     Выразительность {100 * nn.Expression:0}     Развитие {100 * nn.Development:0}     Взаимодействие {100 * nn.Interaction:0}" + bonus, 13, Muted);
                var id = i;
                var b = Btn("", () => Listen(id), "", "Слушать вариант " + (i + 1));
                b.HorizontalAlignment = b.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                b.Content = Stack("27,27,26", title, strip, detail); b.Padding = new(14, 3); b.BorderThickness = new(1);
                string votes = string.Join("\n", take.Edits.Select(e => $"{Metric(e.Metric)} · {e.Notes} нот · {e.Before:0.00} → {e.After:0.00} · " + (e.Accepted ? "принято" : "отменено")));
                ToolTip.SetTip(detail, (report.PairsUsed > 0 ? Explain(nn) + "\n" : "") + stats + "\n" + $"Конфликты · {take.Final.Conflicts}" + (take.Final.Style is { } fit ? $"    Близость к стилю · {fit:P0}" : "") + "\n" + votes);
                buttons.Add(b); rows.Children.Add(b);
            }
            Highlight();
            Notice("Нажмите на вариант для прослушивания или сравните их вслепую.");
        }
        void Highlight()
        {
            for (int i = 0; i < buttons.Count; i++)
            {
                numbers[i].Foreground = Ink(i == selected ? Mint : Text);
                buttons[i].Background = Ink(i == selected ? "#1B302F" : SurfaceColor);
                buttons[i].BorderBrush = Ink(i == selected ? Mint : Edge);
            }
            open.Content = $"Открыть № {selected + 1}";
            UpdateVotes();
        }
        internal void Rate(int stars)
        {
            if (Result == null || work != null) return;
            try
            {
                Votes.Set(ids[selected], Result.Finalists[selected].Final.Neural.Vector, stars);
                UpdateVotes();
            }
            catch (Exception e) { countLabel.Content = "Ошибка записи"; ToolTip.SetTip(countLabel, e.Message); }
        }
        void UpdateVotes()
        {
            voteLabel.Text = Result == null ? "Ваша оценка" : $"Ваша оценка № {selected + 1}";
            try
            {
                var saved = Votes.Read();
                var stars = Result == null ? 0 : saved.GetValueOrDefault(ids[selected])?.Stars ?? 0;
                int pairCount = Pairs.Read().Count; reset.IsEnabled = work == null && saved.Count + pairCount > 0;
                countLabel.Content = $"Оценок {saved.Count}  ·  A/B {pairCount}  ›";
                for (int i = 0; i < ratings.Count; i++)
                {
                    ratings[i].IsEnabled = Result != null && work == null;
                    ratings[i].Background = Ink(i + 1 == stars ? Mint : SurfaceColor);
                    ratings[i].Foreground = Ink(i + 1 == stars ? Bg : Text);
                }
            }
            catch (Exception e)
            {
                reset.IsEnabled = work == null; personalize.IsChecked = false;
                foreach (var b in ratings) b.IsEnabled = false;
                countLabel.Content = "Ошибка чтения оценок"; ToolTip.SetTip(countLabel, e.Message);
            }
        }
        internal void Listen(int i)
        {
            if (work != null || Result == null) return;
            StopListening(); selected = i; Highlight();
            try
            {
                var s = songs[i];
                string section = new[] { "Drop", "Chorus", "Verse", "" }[Math.Max(0, from.SelectedIndex)];
                var marks = s.Markers().ToArray();
                if (!marks.Any(x => x.Label == section)) section = "";
                int tick = marks.FirstOrDefault(x => x.Label == section).Tick;
                int end = marks.Where(x => x.Tick > tick).Select(x => x.Tick).DefaultIfEmpty(s.End).Min();
                playing = new StudioSession(); playing.Open(s); playing.Choose(8, tick);
                audio.AuditionRange = section == "" ? null : [tick, Math.Min(end, tick + 8 * s.Bar)];
                audio.Start(playing, section != "", Silent);
                timer.Start(); stop.IsEnabled = true;
            }
            catch (Exception e) { StopListening(); Notice(e.Message); }
        }
        void StopListening() { timer.Stop(); audio.Stop(); playing = null; stop.IsEnabled = false; }
        internal void Accept() { if (Result != null && work == null) { StopListening(); Close(FileAt(selected)); } }
    }
}
