using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow
{
    internal Window? StemWindow;
    internal static Song StemSelection(Song song, HashSet<int> keep)
    {
        if (keep.Count == 0 || keep.Any(i => i < 1 || i >= song.Tracks.Count)) throw new InvalidDataException("Выберите хотя бы одну партию.");
        return new Song(1, song.Ppq, [song.Tracks[0], .. song.Tracks.Where((_, i) => keep.Contains(i))], song.Pickup);
    }

    async Task PickStemProject()
    {
        if (job != null) return;
        try
        {
            var f = (await StorageProvider.OpenFilePickerAsync(new() { Title = "Откройте track.bard из папки projects в результатах Trainer", AllowMultiple = false, FileTypeFilter = [new("Проект Trainer") { Patterns = ["*.bard"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (f != null) await ImportStemProject(f);
        }
        catch (Exception e) { Message(e.Message); }
    }

    internal async Task ImportStemProject(string path)
    {
        var song = Song.Load(path);
        if (song.StudioMix.Count > 0 || song.Tracks.Count > 8 || song.HookComposer != null || song.Pinned.Count > 0)
            throw new InvalidDataException("Выберите исходный track.bard из Trainer. Для отредактированных проектов используйте Ctrl+O.");
        var dlg = StemWindow = new Window { Title = "Стемы из Trainer", Width = 550, Height = 232 + (song.Tracks.Count - 1) * 48, CanResize = false, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var rows = new StackPanel { Spacing = 5 };
        var boxes = new List<CheckBox>();
        var picked = Txt("", 14, Mint, true);
        var open = Btn("Открыть партии", () => dlg.Close(true), "primary");
        HashSet<int> Selection() => boxes.Select((c, i) => c.IsChecked == true ? i + 1 : 0).Where(i => i != 0).ToHashSet();
        void Update()
        {
            int n = Selection().Count;
            picked.Text = $"Выбрано {n} из {boxes.Count}";
            open.IsEnabled = n > 0;
        }
        foreach (var part in song.Tracks.Skip(1))
        {
            string title = part.Name switch { "Kick" => "Бочка", "Snare" => "Малый барабан", "Hi-Hat" => "Хэт", "Bass" => "Бас", "Lead" => "Мелодия", "Chords" => "Аккорды", "Lead / Instruments" => "Мелодия и аккорды", "Vocal melody" => "Мелодия вокала", _ => part.Name };
            var check = new CheckBox { IsChecked = true, Content = title, FontSize = 15, VerticalAlignment = VerticalAlignment.Center };
            boxes.Add(check);
            check.IsCheckedChanged += (_, _) => Update();
            var row = Line("*,97,62", check, Txt($"Нот {part.Notes.Count}", 13, Muted), Txt($"CH {part.Channel + 1}", 12, Mint, true));
            row.Height = 41;
            rows.Children.Add(PanelBox(row, new(12, 1)));
        }
        Update();
        dlg.Content = PanelBox(Stack("38,34,*,34,50", Line("*,Auto", Txt("Стемы из Trainer", 24, Text, true), Txt($"{song.Bpm} BPM   ·   4/4", 14, Mint, true)),
            Txt("Откроется новый проект с выбранными MIDI-партиями.", 14, Muted),
            new ScrollViewer { Content = rows }, Txt($"Всего нот · {song.Tracks.Sum(t => t.Notes.Count)}    /    Pitch Bend · {song.Tracks.Sum(t => t.Curves.GetValueOrDefault("bend39", []).Length + t.Events.Count(e => e.GetProperty("type").GetString() == "pitchwheel"))}", 13, Muted),
            Line("*,Auto,Auto", picked, Btn("Отмена", () => dlg.Close(false), "plain"), open)), new(22), Bg);
        if (!await dlg.ShowDialog<bool>(this)) return;
        if (session.Dirty && !await Confirm("Открыть выбранные партии без сохранения текущих правок?")) return;
        var result = StemSelection(song, Selection());
        Stop(); versions.Current = null; piano.Layers.Clear(); arrangement.Offset = default; displayedTrack = 0;
        session.Open(result);
        name = "Стемы · " + Path.GetFileNameWithoutExtension(Path.GetFileName(path).Equals("track.bard", StringComparison.OrdinalIgnoreCase) ? Path.GetDirectoryName(path) : path);
        SetView(1);
        Message("Проверьте ноты в клипах. Ctrl+S сохранит проект, «Экспорт» — MIDI.");
    }
}
