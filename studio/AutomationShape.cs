using Avalonia.Controls;
using static BardStudio.Palette;

namespace BardStudio;

public partial class StudioSession
{
    internal static Knot[] Shape(Knot[] previous, int start, int end, int total, double baseline, int shape, int period, double low, double high)
    {
        double At(int tick)
        {
            var a = previous.LastOrDefault(p => p.Tick <= tick);
            var b = previous.FirstOrDefault(p => p.Tick >= tick);
            if (a == null) return b?.Value ?? baseline;
            if (b == null || a.Tick == b.Tick) return a.Value;
            return a.Value + (b.Value - a.Value) * (tick - a.Tick) / (b.Tick - a.Tick);
        }
        var points = previous.Where(p => p.Tick < start || p.Tick >= end).ToList();
        if (start > 0) points.Add(new(start - 1, At(start - 1)));
        if (end < total) points.Add(new(end, At(end)));
        int last = end - 1;
        int step = shape < 2 ? last - start : period / 8;
        for (int t = start; ; t = Math.Min(last, t + step))
        {
            double u = (t - start) / (double)(last - start);
            double phase = (t - start) % period / (double)period;
            double v = shape switch { 0 => u, 1 => 1 - u, 2 => .5 - .5 * Math.Cos(2 * Math.PI * phase), _ => Math.Min(1, phase * 2) };
            points.Add(new(t, low + (high - low) * v));
            if (t == last) break;
        }
        return points.GroupBy(p => p.Tick).Select(g => g.Last()).OrderBy(p => p.Tick).ToArray();
    }
}

public partial class MainWindow
{
    internal Window? ShapeWindow;
    internal async Task AutomationShape()
    {
        if (ShapeWindow != null || target.SelectedIndex < 0) return;
        var key = curve.Key;
        var start = session.Page * session.Song.Bar;
        var end = Math.Min(session.Song.End, start + session.Bars * session.Song.Bar);
        var mix = session.Mix(session.Index);
        double baseline = key switch { "level" => mix.Level, "pan" => mix.Pan, "echo" => mix.Echo, "motion" => .6, "drive" => .24, _ => .5 };
        foreach (var plugin in session.Rack(session.Index))
        {
            if (!key.StartsWith(plugin.Id + "/", StringComparison.Ordinal)) continue;
            var name = key[(key.IndexOf('/') + 1)..];
            baseline = plugin.Values.GetValueOrDefault(name, plugin.Defaults.GetValueOrDefault(name, .5));
        }
        double min = StudioSession.MinValue(key), max = StudioSession.MaxValue(key);
        var dialog = ShapeWindow = new Window { Title = "Автоматизация", Width = 532, Height = 374, CanResize = false, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var panel = new StackPanel { Spacing = 12 };
        panel.Children.Add(Txt(target.SelectedItem?.ToString() ?? key, 18, Text, true));
        panel.Children.Add(Txt($"Замена точек в тактах {session.Page + 1}–{end / session.Song.Bar}  ·  Ctrl+Z отменит правку", 13, Muted));
        var shape = List(["Подъём", "Спад", "Пульсация", "Восстановление"], 2);
        var speed = List(["1 такт", "1/2", "1/4", "1/8", "1/16"], 2);
        shape.SelectionChanged += (_, _) => speed.IsEnabled = shape.SelectedIndex >= 2;
        panel.Children.Add(Line("*,145", Field("Форма", shape), Field("Период", speed)));
        Slider Range(string label, double value)
        {
            var control = new Slider { Minimum = min, Maximum = max, Value = value, Height = 40 };
            var text = Txt("", 14, Mint);
            void Update() => text.Text = max == 1 ? $"{control.Value:P0}" : $"{control.Value:0}";
            control.ValueChanged += (_, _) => Update(); Update();
            panel.Children.Add(Line("85,*,66", Txt(label), control, text));
            return control;
        }
        var low = Range("От", Math.Max(min, baseline - (max - min) * .15));
        var high = Range("До", Math.Min(max, baseline + (max - min) * .15));
        panel.Children.Add(Line("*,Auto,Auto", Txt(""), Btn("Отмена", () => dialog.Close(false), "plain"), Btn("Применить", () => dialog.Close(true), "primary")));
        dialog.Content = PanelBox(panel, new(22));
        try
        {
            if (!await dialog.ShowDialog<bool>(this)) return;
            var points = StudioSession.Shape(session.Part.Curves.GetValueOrDefault(key) ?? [], start, end, session.Song.End, baseline, shape.SelectedIndex, 1920 >> speed.SelectedIndex, low.Value, high.Value);
            Edit(() => session.SetCurve(key, points));
        }
        finally { ShapeWindow = null; }
    }
}
