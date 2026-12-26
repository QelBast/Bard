using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using System.Text.Json;
using static BardStudio.Palette;

namespace BardStudio;

public sealed class PluginSlot(string path, bool instrument, Dictionary<string, double> parameters)
{
    public string Path => path;
    public string? Name;
    public string Filename = System.IO.Path.GetFileName(path);
    public bool Connected => Path.Length > 0;
    public string Label => Name ?? System.IO.Path.GetFileNameWithoutExtension(Filename);
    public bool Instrument => instrument;
    public bool Bypass;
    public Guid Id { get; set; } = Guid.NewGuid();
    public Dictionary<string, double> Defaults => parameters;
    public Dictionary<string, double> Values = new();
}

public partial class MainWindow
{
    readonly StackPanel library = new() { Spacing = 7 };
    readonly Button sounds = new() { Content = "Тембры" };
    readonly SortedSet<string> catalog = new(StringComparer.OrdinalIgnoreCase);
    internal static readonly (string Id, string Name, string Family)[] Sounds = [
        ("auto","По роли партии","Авто"),("keys","Электропиано","Клавиши"),("bell","Стеклянный звон","FM"),
        ("pluck","Короткая струна","FM"),("bass","Плотный бас","Бас"),("sub","Синус","Саб"),
        ("lead","Широкий лид","Синт"),("counter","Мягкий лид","Синт"),("pad","Воздушный пэд","Синт"),
        ("arp","Пульс","Арпеджио"),("chords","Акцент","Аккорды"),("drums","Электронная установка","Ритм"),
        ("neural","Bard · таблицы и FM","Бас"),("growl","Growl · FM","Бас"),("wobble","Wobble · LFO","Бас"),("reese","Reese · расстройка","Бас"),("808","808 · удар","Бас")];

    void LibraryView()
    {
        var ch = displayedTrack = session.Index;
        library.Children.Clear();
        library.Children.Add(Line("*,Auto", Txt(Ru(session.Part.Name), 16, Hue(ch), true), Txt($"Канал {ch}", 12, Muted)));
        SampleControls(ch);
        library.Children.Add(Txt("Инструмент партии", 12, Muted));
        var stack = session.Rack(ch);
        bool external = stack.Any(x => x.Connected && x.Instrument && !x.Bypass);
        foreach (var sound in Sounds)
        {
            bool selected = !external && sound.Id == session.Mix(ch).Instrument;
            var button = Btn("", () =>
            {
                foreach (var slot in stack.Where(x => x.Instrument)) slot.Bypass = true;
                if (stack.Count > 0) session.StoreRack(ch);
                session.SetMix(ch, session.Mix(ch) with { Instrument = sound.Id });
                StopPreview(); LibraryView(); Refresh();
                Message($"Выбран инструмент «{sound.Name}». Нажмите пробел для прослушивания.");
            }, selected ? "tabOn" : "plain");
            button.Content = Line("*,Auto", Txt(sound.Name, 13, selected ? Mint : Text, selected), Txt(selected ? "✓" : sound.Family, 11, selected ? Mint : Muted));
            button.HorizontalContentAlignment = HorizontalAlignment.Stretch;
            button.HorizontalAlignment = HorizontalAlignment.Stretch;
            button.Padding = new Thickness(8, 4);
            button.Height = 32;
            Avalonia.Automation.AutomationProperties.SetName(button, sound.Name);
            library.Children.Add(button);
        }
        library.Children.Add(Rule());
        library.Children.Add(Line("*,Auto", Txt("VST3", 15, Text, true), Btn("Подключить", () => _ = BrowsePlugins(ch))));
        if (stack.Count == 0) library.Children.Add(Txt("Инструмент и цепочка эффектов", 12, Muted));
        foreach (var slot in stack)
        {
            var toggle = Btn(slot.Bypass ? "Выкл" : "Вкл", () =>
            {
                slot.Bypass = !slot.Bypass; session.StoreRack(ch); LibraryView(); Refresh();
            }, slot.Bypass ? "" : "tabOn", "Включить или обойти плагин");
            toggle.IsEnabled = slot.Connected; if (!slot.Connected) toggle.Content = "Нет";
            toggle.Foreground = Ink(slot.Bypass ? Muted : Mint);
            var label = Btn(slot.Label, () => _ = (slot.Connected ? PluginControls(ch, slot) : BrowsePlugins(ch)), "plain", slot.Path);
            label.HorizontalAlignment = HorizontalAlignment.Stretch;
            label.Content = Txt(slot.Label, 13);
            library.Children.Add(Line("Auto,*,Auto", toggle, label, Btn("×", () => { stack.Remove(slot); session.StoreRack(ch); LibraryView(); Refresh(); }, "plain", "Удалить плагин")));
        }
        if (stack.Count > 0) library.Children.Add(Txt(stack.Any(x => !x.Connected) ? "Подключите сохранённые VST3 заново." : "Нажмите на название для настройки.", 12, Muted));
    }

    void Scan(string root)
    {
        if (!Directory.Exists(root)) return;
        var options = new EnumerationOptions { IgnoreInaccessible = true, AttributesToSkip = FileAttributes.ReparsePoint };
        foreach (var path in Directory.EnumerateFileSystemEntries(root, "*", options))
        {
            if (path.EndsWith(".vst3", StringComparison.OrdinalIgnoreCase)) catalog.Add(path);
            else if (Directory.Exists(path)) Scan(path);
        }
    }
    static Window Dialog(string title) => new() { Title = title, Width = 590, Height = 470, MinWidth = 480, MinHeight = 320, WindowStartupLocation = WindowStartupLocation.CenterOwner };
    async Task BrowsePlugins(int ch)
    {
        Stop();
        var dialog = Dialog("VST3 · " + Ru(session.Part.Name));
        var list = new ListBox();
        var info = Txt("Выберите доверенный плагин. Проверяйте источник файла.", 12, Muted);
        void UpdateList()
        {
            list.ItemsSource = catalog.ToArray(); list.SelectedIndex = catalog.Count > 0 ? 0 : -1;
            if (catalog.Count == 0) info.Text = "Плагины не найдены. Укажите файл или папку с VST3.";
        }
        void Search(string root)
        {
            try { Scan(root); UpdateList(); } catch (Exception e) { info.Text = e.Message; }
        }
        var pick = Btn("Выбрать файл", async () =>
        {
            try
            {
                var path = (await dialog.StorageProvider.OpenFilePickerAsync(new() { AllowMultiple = false, FileTypeFilter = [new("VST3") { Patterns = ["*.vst3"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path != null) { catalog.Add(path); UpdateList(); list.SelectedItem = path; }
            }
            catch (Exception e) { info.Text = e.Message; }
        });
        var folder = Btn("Папка", async () =>
        {
            try
            {
                var path = (await dialog.StorageProvider.OpenFolderPickerAsync(new() { AllowMultiple = false })).FirstOrDefault()?.TryGetLocalPath();
                if (path != null)
                {
                    if (path.EndsWith(".vst3", StringComparison.OrdinalIgnoreCase)) { catalog.Add(path); UpdateList(); list.SelectedItem = path; }
                    else Search(path);
                }
            }
            catch (Exception e) { info.Text = e.Message; }
        });
        var names = new ComboBox { IsVisible = false, HorizontalAlignment = HorizontalAlignment.Stretch };
        list.SelectionChanged += (_, _) => { names.IsVisible = false; names.ItemsSource = null; };
        var add = Btn("Подключить", () => { }, "primary");
        using var cancel = new CancellationTokenSource();
        dialog.Closed += (_, _) => cancel.Cancel();
        add.Click += async (_, _) =>
        {
            if (list.SelectedItem is not string path) return;
            add.IsEnabled = false; info.Text = "Проверяю плагин…";
            var file = System.IO.Path.Combine(System.IO.Path.GetTempPath(), Guid.NewGuid() + ".json");
            try
            {
                using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel.Token);
                timeout.CancelAfter(TimeSpan.FromSeconds(30));
                var choice = names.SelectedItem as string;
                List<string> args = ["-m", "bard.live", "--probe", path, file];
                if (choice != null) args.Add(choice);
                await Backend.Run(args.ToArray(), timeout.Token);
                cancel.Token.ThrowIfCancellationRequested();
                using var doc = JsonDocument.Parse(File.ReadAllText(file));
                if (list.SelectedItem as string != path) return;
                if (doc.RootElement.TryGetProperty("options", out var options))
                {
                    names.ItemsSource = options.Deserialize<string[]>(); names.SelectedIndex = 0; names.IsVisible = true;
                    info.Text = "В наборе несколько плагинов. Выберите нужный и нажмите «Подключить».";
                    return;
                }
                var slot = new PluginSlot(path, doc.RootElement.GetProperty("instrument").GetBoolean(),
                    doc.RootElement.GetProperty("knobs").Deserialize<Dictionary<string, double>>()!);
                slot.Name = choice; var rack = session.Rack(ch);
                int saved = rack.FindIndex(x => !x.Connected && x.Filename == slot.Filename && x.Name == choice && x.Instrument == slot.Instrument);
                if (saved >= 0)
                {
                    slot.Id = rack[saved].Id; slot.Bypass = rack[saved].Bypass;
                    slot.Values = rack[saved].Values.Where(x => slot.Defaults.ContainsKey(x.Key)).ToDictionary();
                    rack[saved] = slot;
                }
                else if (slot.Instrument) { rack.RemoveAll(x => x.Instrument); rack.Insert(0, slot); }
                else rack.Add(slot);
                session.StoreRack(ch);
                dialog.Close();
            }
            catch (OperationCanceledException) { info.Text = "Плагин не ответил за 30 секунд."; }
            catch (Exception ex) { info.Text = ex.Message; ToolTip.SetTip(info, ex.Message); }
            finally { File.Delete(file); add.IsEnabled = true; }
        };
        UpdateList();
        Search(System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFiles), "VST3"));
        Search(System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Common", "VST3"));
        dialog.Content = PanelBox(Stack("48,*,Auto,40,48", Txt("Инструменты и эффекты", 18, Text, true), list, names, info, Line("Auto,Auto,*,Auto", pick, folder, new Border(), add)), new(18));
        await dialog.ShowDialog(this); LibraryView(); Refresh();
    }
    async Task PluginControls(int ch, PluginSlot slot)
    {
        var dialog = Dialog(System.IO.Path.GetFileName(slot.Path));
        var fields = new StackPanel { Spacing = 6 };
        if (slot.Defaults.Count == 0) fields.Children.Add(Txt("У плагина нет доступных параметров."));
        foreach (var (name, initial) in slot.Defaults)
        {
            var value = slot.Values.GetValueOrDefault(name, initial);
            var slider = new Slider { Minimum = 0, Maximum = 1, Value = value, Height = 42 };
            var text = Txt($"{value:P0}", 12);
            slider.ValueChanged += (_, _) => { slot.Values[name] = slider.Value; text.Text = $"{slider.Value:P0}"; session.StoreRack(ch); Refresh(); };
            fields.Children.Add(Line("160,*,48,82", Txt(name), slider, text, Btn("Кривая", () =>
            {
                dialog.Close(); SetView(2); target.SelectedIndex = targets.IndexOf($"{slot.Id}/{name}");
            }, "plain")));
        }
        var rack = session.Rack(ch);
        void Shift(int step)
        {
            int i = rack.IndexOf(slot);
            if (i + step >= 0 && i + step < rack.Count && !slot.Instrument && !rack[i + step].Instrument)
            {
                (rack[i], rack[i + step]) = (rack[i + step], rack[i]); session.StoreRack(ch); Refresh(); dialog.Close();
            }
        }
        var actions = Row(Btn("Сбросить", () => { slot.Values = new(slot.Defaults); session.StoreRack(ch); Refresh(); dialog.Close(); }), Btn("Готово", () => dialog.Close(), "primary"));
        if (!slot.Instrument)
        {
            actions.Children.Add(Btn("Выше", () => Shift(-1)));
            actions.Children.Add(Btn("Ниже", () => Shift(1)));
        }
        dialog.Content = PanelBox(Stack("42,*,52", Txt(slot.Instrument ? "Инструмент VST3" : "Эффект VST3", 17, Text, true), new ScrollViewer { Content = fields }, actions), new(18));
        await dialog.ShowDialog(this); LibraryView();
    }
}
