using System.Text.Json;
using System.Text.RegularExpressions;
using Avalonia.Controls;
using Avalonia.Layout;
using static BardStudio.Palette;
namespace BardStudio;

public partial class MainWindow
{

    internal static int Route(string request)
    {
        string s = request.ToLowerInvariant();
        if (new[] { "переход", "стык", "границ", "продюсер" }.Any(s.Contains)) return 4;
        if (new[] { "аранжиров", "несколько трек", "финалист", "версии трека" }.Any(s.Contains)) return 3;
        if (new[] { "выдел", "свинг", "парти", "нот", "клип", "фраз", "бас", "ударн", "фрагмент" }.Any(s.Contains)) return 2;
        return 1;
    }
    Window Popup(string title, int height) => new Window { Title = title, Width = 758, Height = height, CanResize = false, WindowStartupLocation = WindowStartupLocation.CenterOwner };
    internal async Task AssistantHub()
    {
        if (job != null) return;
        Stop();
        var dlg = Popup("AI-ассистент", 560);
        var input = new TextBox { PlaceholderText = "Например, добавь свинг в выделенную фразу", VerticalContentAlignment = VerticalAlignment.Center };
        var go = Btn("Открыть Composer", () => dlg.Close(Route(input.Text ?? "")), "primary");
        input.TextChanged += (_, _) => go.Content = "Открыть " + new[] { "", "Composer", "Copilot", "Director", "Producer" }[Route(input.Text ?? "")];
        Button Mode(int id, string title, string desc)
        {
            var b = Btn("", () => dlg.Close(id));
            b.HorizontalAlignment = HorizontalAlignment.Stretch; b.HorizontalContentAlignment = HorizontalAlignment.Stretch;
            b.Content = Line("125,*,24", Txt(title, 16, Mint, true), Txt(desc, 14, Text), Txt("→", 18, Muted)); b.Height = 60;
            return b;
        }
        dlg.Content = PanelBox(Stack("48,42,48,54,*,34",
            Txt("AI-ассистент", 24, Text, true),
            Txt($"{Ru(session.Part.Name)}   ·   {session.Selection.Count} нот выделено   ·   {session.Song.Bpm} BPM", 14, Mint),
            Line("*,180", input, go), Txt("Или выберите инструмент вручную", 14, Muted),
            new StackPanel
            {
                Spacing = 8,
                Children ={
                Mode(1,"Composer","Обсудить идею, задать темп и форму трека"),
                Mode(2,"Copilot","Изменить выделение или открытую партию"),
                Mode(3,"Director","Сравнить несколько аранжировок по описанию"),
                Mode(4,"Producer","Проверить переходы между секциями")}
            },
            Txt("Инструмент подбирается по ключевым словам. Правки применяются после выбора.", 13, Muted)), new(24), Bg);
        var action = await dlg.ShowDialog<int>(this);
        var text = input.Text?.Trim();
        switch (action)
        {
            case 1: await Conversation(text); break;
            case 2: await OpenCopilot(initial: text); break;
            case 3: if (!string.IsNullOrEmpty(text)) prompt.Text = text; await OpenDirector(); break;
            case 4: await OpenCopilot(producer: true, initial: text); break;
        }
    }
    static string LabelFor(string path)
    {
        var label = "Локальная модель";
        try
        {
            var side = Path.ChangeExtension(path, "json");
            if (File.Exists(side))
            {
                using var meta = JsonDocument.Parse(File.ReadAllText(side));
                var root = meta.RootElement;
                if (root.TryGetProperty("name", out var name)) label = name.GetString() ?? label;
                else if (root.TryGetProperty("styles", out var styles)) label = string.Join(" + ", styles.EnumerateObject().Select(x => x.Name));
            }
        }
        catch (Exception) { }
        return $"{label[..Math.Min(30, label.Length)]}  ·  {File.GetLastWriteTime(path):dd.MM.yy}  ·  {Path.GetFileNameWithoutExtension(path)[^6..]}";
    }
    internal async Task ModelDialog()
    {
        if (job != null) return;
        var dlg = Popup("Модели и стили", 496);
        var folder = Path.Combine(UserHome, "models-v1");
        var active = Path.Combine(folder, "active.json");
        var statusLine = Txt("Выбор действует при следующей генерации. Уже записанные ноты сохранятся.", 13, Muted);
        var rows = new StackPanel { Spacing = 14 };
        var profile = PerformanceModes();
        rows.Children.Add(Line("145,*,112", Txt("Процессор", 15, Mint, true), profile, Txt("Сразу", 13, Muted)));
        bool busy = false;
        dlg.Closing += (_, e) => e.Cancel = busy;
        try
        {
            var mapping = File.Exists(active) ? JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(active)) ?? new() : new Dictionary<string, string>();
            foreach (var (key, title) in new[] { ("composer", "Мелодия"), ("groove", "Ритм"), ("arrangement", "Аранжировка") })
            {
                var names = new List<string> { "default" };
                if (Directory.Exists(folder)) names.AddRange(Directory.EnumerateFiles(folder, key + "-*.pt").Where(f => Regex.IsMatch(Path.GetFileName(f), "^" + key + "-[a-f0-9]{32}\\.pt$")).OrderByDescending(File.GetLastWriteTime).Select(f => Path.GetFileName(f)));
                int current = names.IndexOf(mapping.GetValueOrDefault(key, "default"));
                if (current < 0) statusLine.Text = "Файл модели отсутствует. Примените стандартную модель.";
                var select = List(names.Select(n => n == "default" ? "Стандартная" : LabelFor(Path.Combine(folder, n))).ToArray(), Math.Max(0, current));
                var apply = Btn("Применить", async () =>
                {
                    if (busy || select.SelectedIndex < 0) return;
                    busy = true; rows.IsEnabled = false; statusLine.Text = "Проверяю модель…";
                    try
                    {
                        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60));
                        await Backend.Run(["-m", "bard.model_library", folder, key, names[select.SelectedIndex]], timeout.Token);
                        current = select.SelectedIndex; statusLine.Text = title + " · " + select.SelectedItem;
                    }
                    catch (Exception e) { select.SelectedIndex = Math.Max(0, current); statusLine.Text = e.Message; }
                    finally { busy = false; rows.IsEnabled = true; }
                });
                rows.Children.Add(Line("145,*,112", Txt(title, 15, Text, true), select, apply));
            }
        }
        catch (Exception e) { statusLine.Text = e.Message; }
        dlg.Content = PanelBox(Stack("52,50,*,62,56", Txt("Модели и стили", 24, Text, true),
            Txt("Здесь доступны модели, подключённые из Trainer, и импортированные стили Composer.", 14, Muted),
            rows, statusLine, Line("Auto,Auto,*,Auto", Btn("Подключить .bardstyle", () => dlg.Close(1)), Btn("Личный стиль MIDI", () => dlg.Close(2)), new Border(), Btn("Готово", () => dlg.Close(0), "primary"))), new(24), Bg);
        var result = await dlg.ShowDialog<int>(this);
        if (result == 1) await InstallStyle(false);
        if (result == 2) await EditStyle();
    }
}
