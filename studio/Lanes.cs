using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using static BardStudio.Palette;

namespace BardStudio;

sealed class ClipLane(StudioSession s, Action refresh, Action stop, Action<string> message) : Control
{
    public int At;
    public int First;
    public int Span => Math.Min(s.Length, Bounds.Width < 860 ? 12 : 16);
    int source = -1, target, grab;
    bool resize, drag;
    Point press;
    double Unit => Bounds.Width / Span;
    int Bar(double x) => Math.Clamp(First + (int)Math.Floor(x / Unit), 0, s.Length - 1);
    public void Locate(int bar)
    {
        At = Math.Clamp(bar, 0, s.Length - 1);
        if (At < First || At >= First + Span || First >= s.Length) First = At / Span * Span;
        InvalidateVisual();
    }
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        var p = e.GetPosition(this);
        stop();
        if (First + (int)(p.X / Unit) >= s.Length) return;
        At = Bar(p.X); press = p;
        var (a, b) = s.Region(At);
        s.Choose(s.Index, At * s.Song.Bar);
        if (p.Y >= 32 && e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
        {
            source = a; grab = At - a; resize = p.X > (b - First) * Unit - 10; drag = false;
            e.Pointer.Capture(this);
        }
        refresh(); e.Handled = true;
    }
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        if (source < 0) return;
        var p = e.GetPosition(this);
        if (!drag && Math.Abs(p.X - press.X) < 5) return;
        drag = true;
        target = Math.Max(0, resize ? First + (int)Math.Round(p.X / Unit) : First + (int)Math.Floor(p.X / Unit) - grab);
        InvalidateVisual();
    }
    protected override void OnPointerCaptureLost(PointerCaptureLostEventArgs e) { source = -1; drag = false; InvalidateVisual(); }
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        if (source < 0) return;
        bool commit = drag && new Rect(Bounds.Size).Contains(e.GetPosition(this));
        int a = source;
        source = -1; e.Pointer.Capture(null);
        if (!commit) return;
        try
        {
            if (resize) s.Trim(a, target);
            else if (target != a) s.Place(s.ReadClip(a), target, e.KeyModifiers.HasFlag(KeyModifiers.Control) ? null : a);
            Locate(s.Cursor / s.Song.Bar);
            message("Клип изменён. Ctrl+Z отменит действие.");
        }
        catch (Exception ex) { message(ex.Message); }
        refresh();
    }
    public override void Render(DrawingContext c)
    {
        if (s.Song == null || Bounds.Height < 60) return;
        using var clip = c.PushClip(new Rect(Bounds.Size));
        double h = Bounds.Height - 40;
        Box(c, Bg, 0, 0, Bounds.Width, Bounds.Height);
        string hue = Hue(s.Index);
        for (int j = 0; j < Span; j++)
        {
            double x = j * Unit;
            if (First + j < s.Length)
            {
                Box(c, Edge, x, 0, 1, Bounds.Height);
                Label(c, (First + j + 1).ToString(), x + 8, 15, 12, First + j == At ? Mint : Muted, true);
            }
        }
        var visible = s.Part.Notes.Where(n => n.Start / s.Song.Bar >= First && n.Start / s.Song.Bar < First + Span).ToArray();
        int low = visible.Select(n => n.Pitch).DefaultIfEmpty(60).Min() - 1;
        int high = visible.Select(n => n.Pitch).DefaultIfEmpty(60).Max() + 1;
        var cuts = s.Boundaries(s.Part);
        for (int i = 1; i < cuts.Length; i++)
        {
            int a = cuts[i - 1], b = cuts[i];
            if (b <= First || a >= First + Span) continue;
            double x = (a - First) * Unit + 2, w = (b - a) * Unit - 4;
            bool selected = At >= a && At < b;
            var notes = s.Part.Notes.Where(n => n.Start >= a * s.Song.Bar && n.Start < b * s.Song.Bar).ToArray();
            string color = notes.Length == 0 ? Muted : hue;
            Box(c, Fade(color, selected ? "34" : "16"), x, 31, w, h, 7);
            c.DrawRectangle(null, new Pen(Ink(selected ? color : Edge), selected ? 1.6 : 1), new Rect(x, 31, w, h), 7, 7);
            Box(c, selected ? color : Fade(color, "52"), x, 31, w, 25, 6);
            if (w > 70) Label(c, $"{a + 1}–{b}", Math.Max(6, x + 9), 43, 12, selected ? Bg : Text, true);
            if (w > 155) Label(c, notes.Length == 0 ? "Свободно" : $"Нот  {notes.Length}", x + w - 80, 43, 11, selected ? Bg : Text);
            if (notes.Length == 0) Label(c, "+", x + w / 2 - 5, 31 + h / 2, 20, Muted);
            else
            {

                foreach (var n in notes)
                {
                    double pos = (n.Start / (double)s.Song.Bar - First) * Unit;
                    double y = 66 + (high - n.Pitch) / (double)Math.Max(1, high - low) * (h - 54);
                    double len = Math.Max(2, Math.Min(x + w - pos - 3, (n.End - n.Start) * Unit / s.Song.Bar - 1));
                    Box(c, color, pos + 2, y, len, Math.Clamp(h * .022, 4, 9), 2);
                }
            }
            if (selected) Box(c, color, x + w - 6, h / 2 + 20, 3, 24, 1);
        }
        if (source >= 0 && drag)
        {
            int a = resize ? source : target;
            double width = (resize ? target - source : s.Region(source).Last - source) * Unit;
            Box(c, Fade(Accent, "66"), (a - First) * Unit, 31, width, h, 5);
        }
        Box(c, Mint, (s.Cursor / (double)s.Song.Bar - First) * Unit, 23, 1.6, h + 15);
    }
}

sealed class CurveLane(StudioSession s, Action refresh) : Control
{
    public string Key = "level";
    public string Caption = "Громкость";
    Knot? original, ghost;
    int Begin => s.Page * s.Song.Bar;
    int WidthTicks => Math.Min(s.Bars * s.Song.Bar, s.Song.End - Begin);
    double Min => StudioSession.MinValue(Key);
    double Max => StudioSession.MaxValue(Key);
    double X(int tick) => 52 + (tick - Begin) * (Bounds.Width - 72) / WidthTicks;
    double Y(double value) => Bounds.Height - 18 - (value - Min) / (Max - Min) * (Bounds.Height - 52);
    Point XY(Knot p) => new(X(p.Tick), Y(p.Value));
    Knot[] Points => s.Part.Curves.GetValueOrDefault(Key) ?? [];
    Knot Read(Point p)
    {
        var step = s.Step;
        int tick = Begin + (int)Math.Round((p.X - 52) * WidthTicks / (Bounds.Width - 72) / step) * step;
        double v = Min + (Bounds.Height - 18 - p.Y) * (Max - Min) / (Bounds.Height - 52);
        return new(Math.Clamp(tick, Begin, Begin + WidthTicks), Math.Round(Math.Clamp(v, Min, Max), Max == 1 ? 3 : 0));
    }
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        var p = e.GetPosition(this);
        var hit = Points.FirstOrDefault(k => Math.Abs(X(k.Tick) - p.X) < 9 && Math.Abs(Y(k.Value) - p.Y) < 9);
        if (e.GetCurrentPoint(this).Properties.IsRightButtonPressed)
        {
            if (hit != null) { s.SetCurve(Key, Points.Where(k => k != hit)); refresh(); }
            return;
        }
        original = hit; ghost = hit ?? Read(p);
        e.Pointer.Capture(this); InvalidateVisual(); e.Handled = true;
    }
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        if (ghost == null) return;
        ghost = Read(e.GetPosition(this)); InvalidateVisual();
    }
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        if (ghost == null) return;
        var line = Points.Where(k => k != original).Append(ghost).ToArray();
        if (ghost != original) s.SetCurve(Key, line);
        e.Pointer.Capture(null); refresh();
    }
    protected override void OnPointerCaptureLost(PointerCaptureLostEventArgs e) { original = ghost = null; InvalidateVisual(); }
    public override void Render(DrawingContext c)
    {
        if (s.Song == null || Bounds.Height < 75) return;
        double w = Bounds.Width, h = Bounds.Height;
        Box(c, Bg, 0, 0, w, h);
        for (int i = 0; i <= 4; i++)
        {
            double v = Min + i * (Max - Min) / 4;
            Label(c, Max == 1 ? $"{v * 100:0}%" : v.ToString("0"), 8, Y(v), 11, Muted);
            Box(c, Edge, 52, Y(v), w - 72, 1);
        }
        for (int t = Begin; t < Begin + WidthTicks; t += s.Song.Ppq)
        {
            var x = X(t);
            bool down = t % s.Song.Bar == 0;
            Box(c, down ? Edge : "#21282B", x, 29, 1, h - 42);
            if (down) Label(c, (t / s.Song.Bar + 1).ToString(), x + 5, 14, 11, Muted, true);
        }
        var points = Points.Where(p => p != original).ToList();
        if (ghost != null) points.Add(ghost);
        points.Sort((a, b) => a.Tick.CompareTo(b.Tick));
        if (points.Count == 0)
        {
            Label(c, "Щёлкните по сетке, чтобы добавить первую точку", 74, h / 2 - 12, 13, Text);
            return;
        }
        using var crop = c.PushClip(new Rect(43, 0, w - 50, h));
        var fill = new StreamGeometry();
        using (var g = fill.Open())
        {
            g.BeginFigure(new Point(Math.Min(52, X(points[0].Tick)), h - 18), true);
            g.LineTo(new Point(Math.Min(52, X(points[0].Tick)), Y(points[0].Value)));
            foreach (var point in points) g.LineTo(XY(point));
            g.LineTo(new Point(Math.Max(w - 20, X(points[^1].Tick)), Y(points[^1].Value)));
            g.LineTo(new Point(Math.Max(w - 20, X(points[^1].Tick)), h - 18));
            g.EndFigure(true);
        }
        c.DrawGeometry(Ink(Fade(Mint, "19")), null, fill);
        var pen = new Pen(Ink(Mint), 2);
        Point prev = new(Math.Min(52, X(points[0].Tick)), Y(points[0].Value));
        foreach (var p in points)
        {
            var at = XY(p);
            c.DrawLine(pen, prev, at);
            c.DrawEllipse(Ink(p == ghost ? Accent : Bg), pen, at, 5, 5);
            if (ghost == null && at.X >= 52 && at.X <= w - 20 && points.Count < 12)
                Label(c, Max == 1 ? $"{p.Value * 100:0}%" : p.Value.ToString("0"), at.X - 6, at.Y - 14, 11, Mint, true);
            prev = at;
        }
        c.DrawLine(pen, prev, new Point(Math.Max(prev.X, w - 20), prev.Y));
        if (ghost != null) Label(c, Max == 1 ? $"{ghost.Value * 100:0.#}%" : ghost.Value.ToString("0"), Math.Min(X(ghost.Tick) + 10, w - 64), Math.Max(14, Y(ghost.Value) - 15), 12, Accent, true);
        Box(c, Accent, X(s.Cursor), 26, 1, h - 36);
    }
}


sealed class Waveform : Control
{
    readonly double[] peaks = new double[96];
    public Waveform(SampleData sample)
    {
        Height = 54;
        int frames = sample.Pcm.Length / 2;
        for (int i = 0; i < frames; i++)
        {
            int column = (int)((long)i * peaks.Length / frames);
            peaks[column] = Math.Max(peaks[column], Math.Abs(BitConverter.ToInt16(sample.Pcm, 2 * i) / 32768.0));
        }
        ToolTip.SetTip(this, $"{frames / 44100d / sample.Channels:0.00} с · 44,1 кГц");
    }
    public override void Render(DrawingContext c)
    {
        Box(c, Bg, 0, 0, Bounds.Width, Bounds.Height, 6);
        double step = (Bounds.Width - 16) / peaks.Length;
        for (int i = 0; i < peaks.Length; i++)
        {
            double h = Math.Max(1.5, peaks[i] * (Bounds.Height - 8));
            Box(c, Mint, 8 + i * step, (Bounds.Height - h) / 2, Math.Max(1, step - .65), h, 1);
        }
    }
}

sealed class LevelMeter : Control
{
    double peak;
    public void Set(int percent, bool animate)
    {
        var next = animate ? Math.Max(percent / 100d, peak * .88) : percent / 100d;
        peak = next < .005 ? 0 : next;
        InvalidateVisual();
    }
    public override void Render(DrawingContext c)
    {
        double step = Bounds.Width / 24;
        for (int i = 0; i < 24; i++) Box(c, i < peak * 24 ? (i > 20 ? Accent : Mint) : Edge, i * step, Bounds.Height / 2 - 4, step - 2, 8, 1);
    }
}
