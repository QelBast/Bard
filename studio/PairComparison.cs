using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Threading;
using static BardStudio.Palette;

namespace BardStudio;

internal record PairVote(string Scope, string Reason, int Choice, double[] A, double[] B);

internal sealed class PairLibrary(string path)
{
    public string FileName => path;
    public Dictionary<string, PairVote> Read()
    {
        if (!File.Exists(path)) return new();
        var items = JsonSerializer.Deserialize<Dictionary<string, PairVote>>(File.ReadAllText(path), Taste.Options);
        if (items == null || items.Values.Any(x => x == null || x.A is not { Length: 8 } || x.B is not { Length: 8 }
            || x.A.Concat(x.B).Any(v => v is < 0 or > 1) || x.Choice is < -1 or > 1
            || x.Scope is not ("Full" or "Drop" or "Chorus" or "Verse")
            || x.Reason is not ("all" or "melody" or "rhythm" or "ensemble" or "form")))
            throw new InvalidDataException("Повреждены сравнения A/B.");
        return items;
    }
    public void Set(string key, PairVote? item)
    {
        var items = Read();
        if (item == null) items.Remove(key); else LearningWindow.Put(items, key, item);
        items = LearningWindow.Recent(items, path);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var temp = path + Guid.NewGuid().ToString("N");
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(items, Taste.Options));
            File.Move(temp, path, true);
        }
        finally { File.Delete(temp); }
    }
}

public partial class MainWindow
{
    internal sealed partial class DirectorDialog
    {
        internal readonly PairLibrary Pairs;
        internal PairDialog? Comparison;
        static readonly string[] Traits = ["Плотность мелодии", "Размер скачков мелодии", "Частота ударов бочки", "Доля атак между восьмыми", "Бас вместе с бочкой", "Активность дополнительных голосов", "Контраст динамики", "Изменчивость плотности"];
        static string ScopeLabel(string scope) => scope == "Full" ? "Весь трек" : Ru(scope);
        static string Explain(NeuralScore score)
        {
            var terms = score.Effects.SelectMany(e => e.Value.Select((v, i) => (e.Key, v, i)))
                .Where(t => Math.Abs(t.v) > .00001).OrderByDescending(t => Math.Abs(t.v)).Take(3)
                .Select(t => $"{ScopeLabel(t.Key)} · {Traits[t.i]} {(t.v > 0 ? "повышает" : "снижает")} балл");
            return $"Поправка A/B {score.PairAdjustment:+0.00;-0.00;0}   ·   Общая поправка ограничена ±6\n" + string.Join("\n", terms);
        }
        internal Window? History;
        internal async Task ShowHistory()
        {
            if (History != null) return;
            try
            {
                var votes = Pairs.Read().Values.ToList();
                var dialog = History = new Window
                {
                    Width = 622,
                    Height = 465,
                    CanResize = false,
                    Background = Ink(Bg),
                    WindowStartupLocation = WindowStartupLocation.CenterOwner,
                    Title = "Bard Studio · Мои предпочтения"
                };
                var rows = new StackPanel { Spacing = 6 };
                var scopes = votes.Select(x => x.Scope).Distinct().ToArray();
                var picker = List(scopes.Select(ScopeLabel).ToArray(), scopes.Length == 0 ? -1 : 0);
                picker.IsVisible = scopes.Length > 0;
                var summary = Txt("", 13, Muted);
                void Fill()
                {
                    rows.Children.Clear();
                    if (picker.SelectedIndex < 0)
                    {
                        summary.Text = "Сравните два проекта в A/B, чтобы увидеть различия.";
                        return;
                    }
                    var recent = votes.Where(x => x.Scope == scopes[picker.SelectedIndex]).ToList();
                    summary.Text = $"Сравнений {recent.Count}    ·    Ничьих {recent.Count(x => x.Choice == 0)}    ·    Оценки 1–5 здесь не учитываются";
                    for (int i = 0; i < Traits.Length; i++)
                    {
                        var signs = recent.Where(x => x.Choice != 0 && (x.Reason == "all" || x.Reason == PairDialog.Reasons[i / 2 + 1]))
                            .Select(x => Math.Sign(x.A[i] - x.B[i]) * x.Choice).ToArray();
                        int high = signs.Count(v => v > 0), low = signs.Count(v => v < 0);
                        var trend = high + low == 0 ? "Нет различий или голосов" : $"Выше {high}      Ниже {low}";
                        rows.Children.Add(PanelBox(Line("*,200", Txt(Traits[i], 14), Txt(trend, 13, high + low == 0 ? Muted : Mint)), new(10, 6)));
                    }
                }
                picker.SelectionChanged += (_, _) => Fill(); Fill();
                dialog.Content = PanelBox(Stack("48,32,*,34,40", Line("*,170", Txt("Мои предпочтения", 21, Text, true), picker), summary,
                    new ScrollViewer { Content = rows }, Txt("Считаем, как часто признак был выше или ниже у победителя по выбранной причине.", 13, Muted),
                    Line("*,Auto", Txt("На малой выборке выводы предварительные.", 13, Muted), Btn("Готово", () => dialog.Close(), "primary"))), new(20, 12), Bg);
                await dialog.ShowDialog(this);
            }
            catch (Exception e) { Notice(e.Message); }
            finally { History = null; }
        }
        internal async Task ComparePairs()
        {
            if (Result == null || work != null || Comparison != null) return;
            StopListening();
            try
            {
                var dialog = Comparison = new PairDialog(this);
                await dialog.ShowDialog(this);
                Notice("Сравнения учитываются при следующем отборе.");
            }
            catch (Exception e) { Notice(e.Message); }
            finally { Comparison = null; UpdateVotes(); }
        }

        internal sealed class PairDialog : Window
        {
            readonly DirectorDialog parent;
            readonly Player player = new();
            readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromMilliseconds(100) };
            readonly TextBlock heading = Txt("", 15, Mint, true), info = Txt("", 13, Muted), saved = Txt("", 14, Text, true), difference = Txt("", 13, Muted);
            readonly Button a, b, stop, winA, winB, tie, undo;
            readonly ComboBox scope, reason = List(["Всё вместе", "Мелодия", "Ритм", "Взаимодействие партий", "Развитие"], 0);
            readonly string[] scopes;
            internal static readonly string[] Reasons = ["all", "melody", "rhythm", "ensemble", "form"];
            readonly (int a, int b)[] order;
            int page, active = -1;
            readonly bool[] heard = [false, false];
            StudioSession? session;
            int first;
            string Scope => scopes[Math.Max(0, scope.SelectedIndex)];
            int Left => order[page].a;
            int Right => order[page].b;
            bool Reversed => string.CompareOrdinal(parent.ids[Left], parent.ids[Right]) > 0;
            string Key => Scope + "-" + parent.ids[Reversed ? Right : Left] + "-" + parent.ids[Reversed ? Left : Right];
            double[] Values(int i) => parent.Result!.Finalists[i].Final.Neural.Decisions[Scope];
            internal int Peak => player.Peak;
            internal bool Ready => heard.All(v => v);
            internal PairDialog(DirectorDialog director)
            {
                parent = director;
                Title = "Bard Studio · Сравнение A/B";
                Width = 684; Height = 458; CanResize = false; Background = Ink(Bg);
                WindowStartupLocation = WindowStartupLocation.CenterOwner;
                int[] permutation = [0, 1, 2];
                Random.Shared.Shuffle(permutation);
                order = [(permutation[0], permutation[1]), (permutation[1], permutation[2]), (permutation[2], permutation[0])];
                string[] keys = ["Drop", "Chorus", "Verse", "Full"];
                scopes = keys.Where(k => parent.Result!.Finalists.All(t => t.Final.Neural.Decisions.ContainsKey(k))).ToArray();
                var initial = Array.IndexOf(scopes, keys[Math.Max(0, parent.from.SelectedIndex)]);
                scope = List(scopes.Select(k => ScopeLabel(k) + (k == "Full" ? "" : " · 4 такта")).ToArray(), Math.Max(0, initial));
                a = Btn("▶    Слушать A", () => Play(0)); b = Btn("▶    Слушать B", () => Play(1));
                stop = Btn("■   Стоп", Stop);
                winA = Btn("Выбираю A", () => Vote(1)); winB = Btn("Выбираю B", () => Vote(-1));
                tie = Btn("Наравне", () => Vote(0), "", "Оба варианта равноценны. Сохранить ничью.");
                undo = Btn("Снять выбор", () => Vote(null), "plain");
                foreach (var button in new[] { a, b, winA, winB, tie })
                {
                    button.HorizontalAlignment = button.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                    button.HorizontalContentAlignment = HorizontalAlignment.Center;
                    button.Height = button == a || button == b ? 54 : 38;
                    button.FontSize = button == a || button == b ? 17 : 14;
                }
                var title = Line("*,Auto", Row(Copilot.BrandMark(), Txt("Сравнение A/B", 22, Text, true)), heading);
                var controls = Line("*,*", Field("Фрагмент для повтора", scope), Field("Что важнее при выборе", reason));
                var footer = Line("*,Auto,Auto", Btn("←  Предыдущая пара", () => Move(-1), "plain"), Btn("Следующая пара  →", () => Move(1)), Btn("Готово", () => Close(), "primary"));
                Content = PanelBox(Stack("45,33,70,62,36,48,39,33,*,46", title,
                    Txt("Слушайте в любом порядке. После выбора вы увидите номера проектов и различия между ними.", 13, Muted), controls,
                    Line("*,Auto,*", a, stop, b), info, Line("*,140,*", winA, tie, winB), Line("*,Auto", saved, undo), difference, Rule(), footer), new(22, 15), Bg);
                scope.SelectionChanged += (_, _) => Move(0);
                timer.Tick += (_, _) => Tick();
                Closed += (_, _) => Stop();
                Move(0);
            }
            internal void Move(int step)
            {
                Array.Fill(heard, false); Stop(); page = (page + step + 3) % 3;
                heading.Text = $"Пара {page + 1} из 3";
                RefreshVote();
            }
            void RefreshVote()
            {
                var entry = parent.Pairs.Read().GetValueOrDefault(Key);
                reason.SelectedIndex = entry == null ? 0 : Array.IndexOf(Reasons, entry.Reason);
                undo.IsEnabled = entry != null;
                saved.Text = "Выбор пока не сделан";
                difference.Text = "Сравнивайте мелодию, ритм, взаимодействие партий или развитие.";
                if (entry != null)
                {
                    var verdict = (entry.Choice * (Reversed ? -1 : 1)) switch { 1 => "Выбран A", -1 => "Выбран B", _ => "Ничья" };
                    saved.Text = $"{verdict}   ·   A — № {Left + 1}     B — № {Right + 1}   ·   {reason.SelectedItem}";
                    var changes = Values(Left).Zip(Values(Right), (x, y) => x - y).Select((v, i) => (v, i))
                        .Where(t => Math.Abs(t.v) > .00001 && (reason.SelectedIndex == 0 || t.i / 2 == reason.SelectedIndex - 1))
                        .OrderByDescending(t => Math.Abs(t.v)).Take(2).Select(t => $"{Traits[t.i]} выше в {(t.v > 0 ? "A" : "B")}").ToArray();
                    difference.Text = changes.Length == 0 ? "По выбранным признакам различий нет." : string.Join("   ·   ", changes);
                }
                ToolTip.SetTip(difference, difference.Text);
                Paint();
            }
            internal void Vote(int? choice)
            {
                if (choice != null && (!Ready || choice is < -1 or > 1)) return;
                try
                {
                    var left = Values(Left); var right = Values(Right);
                    parent.Pairs.Set(Key, choice is int c ? new PairVote(Scope, Reasons[Math.Max(0, reason.SelectedIndex)], Reversed ? -c : c, Reversed ? right : left, Reversed ? left : right) : null);
                    RefreshVote();
                }
                catch (Exception e) { info.Text = e.Message; }
            }
            internal void Play(int side)
            {
                try
                {
                    var song = parent.songs[side == 0 ? Left : Right];
                    first = Scope == "Full" ? 0 : song.Markers().First(m => m.Label == Scope).Tick;
                    session = new StudioSession(); session.Open(song); session.Choose(8, first);
                    player.AuditionRange = [first, Scope == "Full" ? song.End : first + 4 * song.Bar];
                    player.Start(session, true, parent.Silent);
                    active = side; timer.Start(); Paint(); info.Text = "Подготовка звука…";
                }
                catch (Exception e) { Stop(); info.Text = e.Message; }
            }
            internal void Tick()
            {
                if (session == null) return;
                player.Tick(session);
                if (!player.Playing) { var error = player.Error; Stop(); info.Text = error ?? "Прослушивание завершено."; return; }
                if (player.Peak > 0 && !heard[active]) { heard[active] = true; Paint(); }
                if (heard[active]) info.Text = $"Сейчас звучит {(active == 0 ? "A" : "B")}    ·    Такт {1 + Math.Max(0, session.Cursor - first) / session.Song.Bar}    ·    Повтор";
            }
            void Stop() { timer.Stop(); player.Stop(); session = null; active = -1; Paint(); info.Text = Ready ? "Оба варианта прослушаны. Выберите один или отметьте ничью." : "Прослушайте A и B, затем выберите вариант или отметьте ничью."; }
            void Paint()
            {
                stop.IsEnabled = active >= 0;
                winA.IsEnabled = winB.IsEnabled = tie.IsEnabled = Ready;
                for (int i = 0; i < 2; i++)
                {
                    var button = i == 0 ? a : b;
                    button.Background = Ink(active == i ? "#21413E" : SurfaceColor);
                    button.Foreground = Ink(active == i ? Mint : Text);
                    button.Content = $"▶    Слушать {(i == 0 ? "A" : "B")}{(heard[i] ? "    ✓" : "")}";
                }
            }
        }
    }
}
