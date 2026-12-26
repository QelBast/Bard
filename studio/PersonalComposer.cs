using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using static BardStudio.Palette;

namespace BardStudio;

internal record ComposerSettings(bool Enabled, int[] Levels, int Memory = 70, int Hooks = 4, bool Relay = true)
{
    public static ComposerSettings Read(string file)
    {
        if (!File.Exists(file)) return new(true, [70, 70, 70, 70]);
        var settings = JsonSerializer.Deserialize<ComposerSettings>(File.ReadAllText(file), Taste.Options);
        if (settings?.Levels is not { Length: 4 } || settings.Hooks is not (0 or 2 or 4 or 8) || settings.Memory is < 0 or > 100 || settings.Levels.Any(x => x is < 0 or > 100))
            throw new InvalidDataException("Не удалось прочитать настройки композитора.");
        return settings;
    }

    public void Save(string file)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        var tmp = file + Guid.NewGuid().ToString("N");
        try
        {
            File.WriteAllText(tmp, JsonSerializer.Serialize(this, Taste.Options));
            File.Move(tmp, file, true);
        }
        finally { File.Delete(tmp); }
    }
}

public partial class MainWindow
{
    internal string ComposerFile => styleFile + ".composer";
    internal ComposerSettings Composer = new(true, [70, 70, 70, 70]);
    internal ComposerWindow? ComposerEditor;
    readonly Button composerButton = new() { HorizontalAlignment = HorizontalAlignment.Stretch, VerticalContentAlignment = VerticalAlignment.Center, Padding = new(6, 0) };
    void InitComposer()
    {
        try { Composer = ComposerSettings.Read(ComposerFile); }
        catch (Exception e) { Composer = Composer with { Enabled = false }; Message(e.Message); }
        composerButton.Click += async (_, _) => await EditComposer();
        ComposerCaption();
    }
    void ComposerCaption()
    {
        bool enabled = Composer.Enabled && Composer.Levels.Any(v => v > 0);
        bool history = false;
        try { history = new ListenerRatings(styleFile + ".ratings").Read().Count > 0 || new PairLibrary(styleFile + ".pairs").Read().Count > 0; }
        catch (Exception) { composerButton.Content = "Мой вкус  !"; ToolTip.SetTip(composerButton, "Не удалось прочитать историю оценок."); return; }
        composerButton.Content = "Мой вкус  " + (enabled && history ? "●" : "›");
        composerButton.Foreground = Ink(enabled && history ? Mint : Text);
        ToolTip.SetTip(composerButton, "Personal Composer · " + (enabled ? "Настроить влияние оценок и сравнений A/B на новые партии" : "Влияние оценок на сочинение выключено"));
    }
    internal async Task EditComposer()
    {
        if (job != null || ComposerEditor != null) return;
        try
        {
            Stop();
            var dialog = ComposerEditor = new ComposerWindow(this);
            if (await dialog.ShowDialog<ComposerSettings?>(this) is { } settings)
            {
                Composer = settings; ComposerCaption();
                Message("Настройки композитора сохранены. Открытый проект не изменён.");
            }
        }
        catch (Exception e) { Message(e.Message); }
        finally { ComposerEditor = null; }
    }

    // Song Director passes the history paths explicitly when its own switch is on.
    internal string[] ComposerArguments(string[] extra)
    {
        var args = new List<string>(extra);
        args.AddRange(["--memory", Composer.Memory.ToString()]);
        args.AddRange(["--hooks", Composer.Hooks.ToString()]);
        if (File.Exists(ArrangementFile)) args.AddRange(["--arrangement-profile", ArrangementFile]);
        if (Composer.Enabled && File.Exists(HookFile)) args.AddRange(["--hook-feedback", HookFile]);
        if (!Composer.Relay) args.Add("--no-relay");
        string library = Path.Combine(UserHome, "models-v1");
        if (!Environment.GetCommandLineArgs().Contains("--check") && File.Exists(Path.Combine(library, "active.json")))
            args.AddRange(["--library", library]);
        int[] levels = Composer.Enabled ? Composer.Levels : [0, 0, 0, 0];
        if (!args.Contains("--director") && levels.Any(x => x > 0))
        {
            if (File.Exists(styleFile + ".ratings")) args.AddRange(["--ratings", styleFile + ".ratings"]);
            if (File.Exists(styleFile + ".pairs")) args.AddRange(["--pairs", styleFile + ".pairs"]);
        }
        if (Intent.Count > 0) args.AddRange(["--intent", JsonSerializer.Serialize(Intent)]);
        args.Add("--preference-strength");
        args.AddRange(levels.Select(v => v.ToString()));
        return args.ToArray();
    }

    internal sealed class ComposerWindow : Window
    {
        readonly MainWindow owner;
        internal readonly Slider[] Sliders = [new(), new(), new(), new()];
        internal readonly Slider Memory = new() { Maximum = 100, TickFrequency = 1, IsSnapToTickEnabled = true, Height = 40 };
        internal readonly ComboBox Hooks = List(["Выкл.", "2 варианта", "4 варианта", "8 вариантов"], 2);
        internal readonly CheckBox Relay = new() { Content = "Передать другим партиям" };
        readonly CheckBox enabled = new() { Content = "Учитывать при сочинении" };
        readonly TextBlock status = Txt("", 13, Muted);
        public ComposerWindow(MainWindow studio)
        {
            owner = studio;
            Title = "Bard Studio · Personal Composer";
            Width = 664; Height = 648; CanResize = false; Background = Ink(Bg);
            WindowStartupLocation = WindowStartupLocation.CenterOwner;
            int stars = 0, pairs = 0;
            try
            {
                stars = new ListenerRatings(owner.styleFile + ".ratings").Read().Count;
                pairs = new PairLibrary(owner.styleFile + ".pairs").Read().Count;
            }
            catch (Exception e) { status.Text = e.Message; }
            enabled.IsChecked = owner.Composer.Enabled;
            var title = Line("*,Auto", Row(Copilot.BrandMark(), Txt("Personal Composer", 22, Text, true)), enabled);
            var hints = new[] { "Плотность нот, интервалы и возврат темы", "Бочка и акценты между восьмыми", "Бас, контрмелодия и внутренний голос", "Контраст секций и смена плотности" };
            var labels = new[] { "Мелодия", "Ритм", "Партии", "Структура" };
            var panel = new StackPanel { Spacing = 7 };
            for (int i = 0; i < 4; i++)
            {
                var slider = Sliders[i];
                slider.Maximum = 100; slider.TickFrequency = 1; slider.IsSnapToTickEnabled = true;
                slider.Value = owner.Composer.Levels[i]; slider.Height = 44;
                var value = Txt($"{slider.Value:0} %", 15, Mint, true);
                slider.ValueChanged += (_, _) => value.Text = $"{slider.Value:0} %";
                Avalonia.Automation.AutomationProperties.SetName(slider, labels[i]);
                panel.Children.Add(PanelBox(Line("*,203,54", Stack("25,24", Txt(labels[i], 15, Text, true), Txt(hints[i], 13, Muted)), slider, value), new(14, 8)));
            }
            enabled.IsCheckedChanged += (_, _) => panel.IsEnabled = enabled.IsChecked == true;
            panel.IsEnabled = enabled.IsChecked == true;
            if (status.Text == "") status.Text = stars + pairs == 0 ? "Для начала оцените варианты в Song Director или сравните их в A/B." : "Чем выше процент, тем сильнее прошлые оценки влияют на новые партии.";
            Memory.Value = owner.Composer.Memory;
            Avalonia.Automation.AutomationProperties.SetName(Memory, "Возврат темы");
            var number = Txt($"{Memory.Value:0} %", 15, Mint, true);
            Memory.ValueChanged += (_, _) => number.Text = $"{Memory.Value:0} %";
            var memoryBox = PanelBox(Line("*,203,54", Stack("25,24", Txt("Возврат темы", 15, Mint, true), Txt("Чем выше, тем длиннее повтор", 13, Muted)), Memory, number), new(14, 8), "#18302F");
            Hooks.VerticalAlignment = VerticalAlignment.Center;
            Hooks.SelectedIndex = Array.IndexOf(new[] { 0, 2, 4, 8 }, owner.Composer.Hooks);
            Relay.IsChecked = owner.Composer.Relay;
            Relay.IsEnabled = Hooks.SelectedIndex > 0;
            Hooks.SelectionChanged += (_, _) => Relay.IsEnabled = Hooks.SelectedIndex > 0;
            var hookRow = Line("*,154,232", Txt("Главный мотив", 15, Mint, true), Hooks, Relay);
            var restore = Btn("По умолчанию", () => { enabled.IsChecked = true; Memory.Value = 70; Hooks.SelectedIndex = 2; Relay.IsChecked = true; foreach (var slider in Sliders) slider.Value = 70; }, "plain");
            var footer = Line("*,Auto,Auto", restore, Btn("Отмена", () => Close()), Btn("Сохранить", Commit, "primary"));
            Content = PanelBox(Stack("44,32,*,62,52,28,28,48", title, Line("*,Auto", Txt("Влияние предпочтений", 14, Text, true), Txt($"Оценок {stars}    ·    Сравнений A/B {pairs}", 13, Mint)), panel, memoryBox, hookRow, status,
                Txt("Прослушать варианты после генерации можно в меню «Проект» → «Главный мотив».", 13, Muted), footer), new(22, 12), Bg);
        }
        internal void Commit()
        {
            try
            {
                var settings = new ComposerSettings(enabled.IsChecked == true, Sliders.Select(s => (int)Math.Round(s.Value)).ToArray(), (int)Memory.Value, new[] { 0, 2, 4, 8 }[Hooks.SelectedIndex], Relay.IsChecked == true);
                settings.Save(owner.ComposerFile);
                Close(settings);
            }
            catch (Exception e) { status.Text = e.Message; }
        }
    }
}
