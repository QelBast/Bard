using System.Text.RegularExpressions;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Threading;
using static BardStudio.Palette;

namespace BardStudio;

internal record Draft(Recipe Recipe, string Scope, Dictionary<string, double[]> Intent)
{
    static readonly string[] Labels = ["Ноты мелодии", "Скачки мелодии", "Бочка", "Синкопы", "Бас с бочкой", "Дополнительные голоса", "Контраст", "Смена плотности", "Бас", "Повтор темы"];
    public IEnumerable<string> Details() => Intent.SelectMany(pair => pair.Value.Select((v, i) => (v, i)).Where(t => t.v != 0)
        .Select(t => $"{(pair.Key == "Full" ? "Весь трек" : Ru(pair.Key))}  ·  {Labels[t.i]}  {(t.v > 0 ? "↑" : "↓")} {Math.Abs(t.v):P0}"));
    public Draft Next(string input)
    {
        var text = input.ToLowerInvariant().Replace('ё', 'е');
        var recipe = Recipe.Parse(input);
        var changes = Intent.ToDictionary(x => x.Key, x => x.Value.ToArray());
        string scope = Scope;
        foreach (var clause in Regex.Split(text, @"[,.;\n]|\s+а\s+|\s+и\s+"))
        {
            bool Has(string pattern) => Regex.IsMatch(clause, pattern);
            if (Has("во всем|весь трек|везде|всюду")) scope = "Full";
            else if (Has("припев")) scope = "Chorus";
            else if (Has("куплет")) scope = "Verse";
            else if (Has("дроп")) scope = "Drop";
            if (Has(@"не меня|не трог|оставь как|не добав|не убира|не надо")) continue;
            if (Has("сбрось|сбросить|убери настройки"))
            {
                if (scope == "Full") changes.Clear(); else changes.Remove(scope);
                continue;
            }
            if (Has("быстрее|медленнее"))
            {
                int step = int.TryParse(Regex.Match(clause, @"на\s*(\d{1,2})\b").Groups[1].Value, out int n) ? n : 5;
                recipe = recipe with { Tempo = Math.Clamp(Recipe.Tempo + (Has("быстрее") ? step : -step), 40, 220) };
            }
            int sign = Has("меньше|реже|пореже|плавн|мягче|разред|слабее|спокойн|мало|сниз|убав|проще|ровнее") ? -1 :
                Has("больше|чаще|плотн|активн|усиль|ярче|добав|сильнее|энергич|резче|контрастн|верни") ? 1 : 0;
            var intent = AssistantNet.Classify(clause);
            if (Has(@"\b(где|почему|какие|какая|зачем|какой)\b")) continue;
            if (Has("не хватает")) sign = 1;
            else if (Has("убери|слишком много|разгрузи")) sign = -1;
            if (sign == 0 && intent is >= 0 and < 20) sign = intent % 2 == 0 ? 1 : -1;
            if (sign == 0) continue;
            var lanes = Has("контрмелод|голос|полифони") ? new[] { 5 } : Has("боч") && Has("бас") ? new[] { 4 } :
                Has("бас") ? new[] { 8 } : Has("боч") ? new[] { 2 } : Has("синкоп|смещен") ? new[] { 3 } :
                Has("скач|интервал|плавн") ? new[] { 1 } : Has(@"тем[уаы]\b|мотив") ? new[] { 9 } :
                Has("мелоди|нот") ? new[] { 0 } : Has("контраст") ? new[] { 6 } : Has("смен|развити") ? new[] { 7 } :
                Has("ритм|ударн") ? new[] { 2, 3 } : Has("спокойн|энергич|плотн|разред") ? new[] { 0, 2, 5, 8 } : Array.Empty<int>();
            if (intent is >= 0 and < 20 && (lanes.Length == 0 || Has("не хватает|слишком|убери|разгрузи|прибавь|раскачай|повтори|свяжи|подружи|разведи|дых|дыш|ответ|подголос|пик|перепад|низ|освободи|хук|подчеркни|устал|надоел|не повторяй")))
            {
                lanes = [intent / 2]; sign = intent % 2 == 0 ? 1 : -1;
            }
            if (lanes.Length == 0) continue;
            if (!changes.TryGetValue(scope, out var controls)) changes[scope] = controls = new double[10];
            foreach (int i in lanes) controls[i] = Math.Clamp(controls[i] + sign * (Has("чуть|немного") ? .2 : .5), -1, 1);
        }
        return new(recipe, scope, changes);
    }
}

public partial class MainWindow
{
    internal Dictionary<string, double[]> Intent = new();
    string lastScope = "Full";
    internal ChatWindow? Chat;
    readonly Button chatButton = new() { Content = "Ассистент", Padding = new(5, 0), Foreground = Ink(Mint), VerticalContentAlignment = VerticalAlignment.Center };
    internal async Task Conversation(string? initial = null)
    {
        if (job != null || Chat != null) return;
        try
        {
            Stop();
            if (promptApplied != prompt.Text) ParsePrompt();
            if (promptApplied != prompt.Text) return;
            Chat = new ChatWindow(new(Read(), lastScope, Intent), this);
            if (!string.IsNullOrWhiteSpace(initial)) Chat.Opened += async (_, _) => await Chat.Ask(initial);
            bool? generateNow = await Chat.ShowDialog<bool?>(this);

            if (generateNow == null) return;
            var d = Chat.Current;
            Intent = d.Intent; lastScope = d.Scope;
            ApplyRecipe(d.Recipe);
            var r = d.Recipe;
            promptApplied = prompt.Text = $"{genre.SelectedItem}, {Recipe.Keys[r.Key]} {mode.SelectedItem}, {r.Tempo} BPM, {r.Bars} тактов, свинг {r.Swing}%, сид {r.Seed}";
            chatButton.Content = d.Details().Any() ? "Ассистент ●" : "Ассистент";
            ToolTip.SetTip(chatButton, string.Join("\n", d.Details().Prepend("Настройки генерации")));
            Message("Замысел принят. Изменения действуют при следующей генерации.");
            if (generateNow.Value) await Generate();
        }
        catch (Exception e) { Message(e.Message); }
        finally { Chat = null; }
    }
    void ApplyRecipe(Recipe r)
    {
        updating = true;
        try
        {
            genre.SelectedIndex = r.Genre; tempo.Text = r.Tempo.ToString(); tonic.SelectedIndex = r.Key; mode.SelectedIndex = r.Mode;
            bars.Text = r.Bars.ToString(); seed.Text = r.Seed.ToString(); feel.Value = r.Feel; swing.Value = r.Swing;
        }
        finally { updating = false; }
    }
    internal sealed partial class ChatWindow : Window
    {
        readonly Stack<Draft> history = new();
        readonly StackPanel conversation = new() { Spacing = 9 }, changes = new() { Spacing = 8 };
        readonly ScrollViewer log;
        readonly TextBlock spec = Txt("", 14, Text, true);
        readonly TextBox input = new() { PlaceholderText = "Например, в куплете меньше баса", MaxLength = 500 };
        readonly Button back;
        internal Draft Current;
        internal ChatWindow(Draft draft, MainWindow studio)
        {
            Current = draft; owner = studio;
            Closed += (_, _) => cancel.Cancel();
            reviewAction = Btn("Правки в Copilot", async () => await OpenFinding());
            reviewAction.IsEnabled = false;
            Title = "Bard Studio · Neural Composer Assistant"; Width = 865; Height = 585; MinWidth = 780; MinHeight = 525;
            WindowStartupLocation = WindowStartupLocation.CenterOwner; Background = Ink(Bg);
            log = new ScrollViewer { Content = conversation };
            back = Btn("Шаг назад", () => { if (history.TryPop(out var old)) { Current = old; Say("Вернула предыдущие настройки."); RefreshDraft(); } }, "plain");
            var title = Line("*,Auto", Row(Copilot.BrandMark(), Txt("Neural Composer Assistant", 21, Text, true)), back);
            var summary = PanelBox(Stack("32,*", Txt("План генерации", 15, Mint, true), new ScrollViewer { Content = changes }), new(12, 6));
            var chips = Line("*,Auto", Row(Btn("Что улучшить?", async () => await Ask("Что улучшить")), Btn("Аккорды", async () => await Ask("Какие здесь аккорды")), Btn("Конфликты", async () => await Ask("Проверь конфликты")), Btn("Паузы", async () => await Ask("Найди паузы"))), reviewAction);
            async void Submit() { if (!input.IsEnabled) return; var text = input.Text ?? ""; input.Text = ""; await Ask(text); if (!cancel.IsCancellationRequested) input.Focus(); }
            input.KeyDown += (_, e) => { if (e.Key == Avalonia.Input.Key.Enter) { e.Handled = true; Submit(); } };
            Content = PanelBox(Stack("48,37,*,46,44,52", title, spec, Line("*,300", log, summary), chips,
                Line("*,Auto", input, Btn("Отправить", Submit)), Line("*,Auto", Btn("Отмена", () => Close(null), "plain"),
                Row(Btn("Сбросить акценты", () => Send("Везде сбросить")), Btn("Применить", () => Commit(false)), Btn("Создать трек", () => Commit(true), "primary")))), new(20, 12), Bg);
            Say("Спросите, что улучшить в открытом проекте, или уточните план нового трека. Например, «в куплете дай мелодии дышать, а в дропе раскачай грув».");
            RefreshDraft();
        }
        internal void Commit(bool now) => Close((bool?)now);
        void Say(string text, bool user = false)
        {
            var t = Txt(text, 14, user ? Text : Mint); t.TextWrapping = TextWrapping.Wrap; t.TextTrimming = TextTrimming.None;
            conversation.Children.Add(PanelBox(t, new(12, 10), user ? SurfaceColor : "#17302F"));
            Dispatcher.UIThread.Post(() => log.ScrollToEnd(), DispatcherPriority.Background);
        }
        void RefreshDraft()
        {
            var r = Current.Recipe;
            spec.Text = $"План    ·    {Recipe.Genres[r.Genre]}    ·    {r.Tempo} BPM    ·    {Recipe.Keys[r.Key]} {Recipe.Modes[r.Mode]}    ·    {r.Bars} тактов    ·    Свинг {r.Swing}%    ·    Сид {r.Seed}";
            changes.Children.Clear();
            changes.Children.Add(Txt("Сейчас  ·  " + (Current.Scope == "Full" ? "весь трек" : Ru(Current.Scope)), 14, Accent, true));
            foreach (var line in Current.Details().DefaultIfEmpty("Без дополнительных акцентов"))
            {
                var item = Txt(line, 13); ToolTip.SetTip(item, line); changes.Children.Add(item);
            }
            back.IsEnabled = history.Count > 0;
        }
        internal void Send(string request)
        {
            if (string.IsNullOrWhiteSpace(request)) return;
            Say(request, true);
            Draft next; try { next = Current.Next(request); } catch (ArgumentException ex) { Say(ex.Message); return; }
            var added = next.Details().Except(Current.Details()).ToList();
            if (next.Recipe == Current.Recipe && next.Scope == Current.Scope && next.Details().SequenceEqual(Current.Details()))
            {
                Say("Не нашла новых настроек. Попробуйте «быстрее на 5», «больше синкоп» или «чаще повторяй тему»."); return;
            }
            history.Push(Current); Current = next; RefreshDraft();
            Say(added.Count > 0 ? string.Join("\n", added) : "Обновила план. Проверьте параметры перед генерацией.");
        }
    }
}
