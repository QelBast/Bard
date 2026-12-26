using Avalonia.Controls;
using Avalonia.Layout;
using static BardStudio.Palette;
namespace BardStudio;

public partial class MainWindow
{
    internal record MatchRow(int Start, int Source, double Score);
    internal static List<MatchRow> ThemeMatches(Part track, int bar)
    {
        // Sparse index of attacks, snapped to a sixteenth. Ignore velocity and holds.
        var rows = new List<MatchRow>();
        var postings = new Dictionary<(int, int), List<int>>();
        var sizes = new Dictionary<int, int>();
        var groups = track.Notes.GroupBy(n => n.Start / (bar * 4)).OrderBy(g => g.Key);
        foreach (var group in groups.Take(512))
        {
            int start = group.Key * 4 + 1;
            var keys = group.Select(n => (Math.Min(63, (n.Start % (bar * 4) + bar / 32) / (bar / 16)), n.Pitch)).ToHashSet();
            var counts = new Dictionary<int, int>();
            foreach (var key in keys)
            {
                if (!postings.TryGetValue(key, out var earlier)) postings[key] = earlier = [];
                foreach (int src in earlier) counts[src] = counts.GetValueOrDefault(src) + 1;
                earlier.Add(start);
            }
            sizes[start] = keys.Count;
            var best = counts.Select(k => new MatchRow(start, k.Key, (double)k.Value / (keys.Count + sizes[k.Key] - k.Value)))
                .OrderByDescending(x => x.Score).ThenBy(x => x.Source).FirstOrDefault();
            rows.Add(best ?? new MatchRow(start, 0, 0));
        }
        return rows;
    }
    internal async Task ThemeMap()
    {
        if (job != null) return;
        Stop();
        var song = session.Song;
        int index = song.Tracks.FindIndex(t => t.Role == "lead" && t.Notes.Count > 0);
        if (index < 1) index = session.Index;
        var dlg = Popup("Карта повторов", 565);
        var list = new StackPanel { Spacing = 6 };
        var rows = ThemeMatches(song.Tracks[index], song.Bar);
        var markers = song.Markers().OrderBy(x => x.Tick).ToArray();
        string Section(int bar)
        {
            var label = markers.LastOrDefault(x => x.Tick <= (bar - 1) * song.Bar).Label;
            return label == null ? "Фраза" : Ru(label);
        }
        foreach (var m in rows)
        {
            var from = Btn($"Такт {m.Source}", () => dlg.Close(m.Source));
            from.IsVisible = m.Source != 0;
            var to = Btn($"Такт {m.Start}", () => dlg.Close(m.Start));
            var fill = new Border { Height = 6, Background = Ink(Mint), CornerRadius = new(3), HorizontalAlignment = HorizontalAlignment.Left, Width = 144 * m.Score };
            var meter = new Border { Width = 144, Height = 6, Background = Ink("#40484B"), CornerRadius = new(3), Child = fill, VerticalAlignment = VerticalAlignment.Center };
            list.Children.Add(PanelBox(Line("130,110,*,68,112", Txt(Section(m.Start), 14, Text, true), to, meter, Txt(m.Source == 0 ? "—" : $"{m.Score:P0}", 14, Mint, true), from), new(12, 7)));
        }
        if (rows.Count < 2) list.Children.Add(Txt("Для сравнения нужны хотя бы две непустые четырёхтактовые фразы.", 14, Muted));
        dlg.Content = PanelBox(Stack("50,40,36,*,43,42",
            Line("*,Auto", Txt("Карта повторов", 23, Text, true), Txt(Ru(song.Tracks[index].Name), 15, Mint, true)),
            Txt("Выберите такт, чтобы открыть фразу в нотном редакторе. Пробел начнёт воспроизведение.", 14, Muted),
            Line("142,145,*,132", Txt("Секция", 13, Muted), Txt("Начало", 13, Muted), Txt("Сходство нот", 13, Muted), Txt("Похожа на", 13, Muted)),
            new ScrollViewer { Content = list },
            Txt("Сравниваются высота и начало нот по сетке 1/16. Справа — самая близкая ранняя фраза.", 13, Muted),
            Line("*,Auto", Txt(rows.Count == 512 ? "Показаны первые 512 фраз" : "Длина фразы  ·  4 такта", 13, Muted), Btn("Закрыть", () => dlg.Close(0)))), new(22), Bg);
        var bar = await dlg.ShowDialog<int>(this);
        if (bar > 0 && session.Song == song)
        {
            zoom.SelectedIndex = 1;
            session.Choose(index, (bar - 1) * song.Bar);
            SetView(0); Refresh(); piano.Focus();
        }
    }
}
