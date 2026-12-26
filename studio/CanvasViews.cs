using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.Input;
using System.Globalization;
using static BardStudio.Palette;

namespace BardStudio;

static class Palette
{
    public const string Bg = "#101315", SurfaceColor = "#191D20", Edge = "#343A3F", Text = "#F4F5F3", Muted = "#AFB8BC", Accent = "#FFB477", Mint = "#73E6CB";
    static readonly string[] Hues = ["#B7A6FF", "#FF977C", "#F6AE74", "#F9C871", "#DE9DAF", "#6ADAC8", "#76C9F4", "#8AABFF", "#72E5CF", "#C995EF", "#F28FBA", "#70D6A8"];
    static readonly Dictionary<string, IBrush> BrushesByColor = new();
    public static IBrush Ink(string color)
    {
        if (!BrushesByColor.TryGetValue(color, out var brush)) BrushesByColor[color] = brush = Brush.Parse(color);
        return brush;
    }
    public static string Hue(int i) => Hues[i % Hues.Length];
    public static string Fade(string hex, string alpha) => "#" + alpha + hex[1..];
    public static string Ru(string label) => label switch
    {
        "Kick" => "Бочка",
        "Snare" => "Малый барабан",
        "Hats" => "Хэты",
        "Percussion" => "Перкуссия",
        "Synth Bass" => "Синт-бас",
        "Arpeggio" => "Арпеджио",
        "Synth Stabs" => "Аккорды",
        "Lead" => "Мелодия",
        "Atmosphere" => "Атмосфера",
        "Countermelody" => "Контрмелодия",
        "Inner Voice" => "Внутр. голос",
        "Intro" => "Интро",
        "Verse" => "Куплет",
        "Chorus" => "Припев",
        "Build" => "Разгон",
        "Drop" => "Дроп",
        "Breakdown" => "Брейк",
        "Outro" => "Финал",
        _ => label
    };
    public static string Pitch(int n) => new[] { "C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B" }[n % 12] + (n / 12 - 1);
    public static void Box(DrawingContext c, string color, double x, double y, double w, double h, double r = 0)
    {
        if (w > 0 && h > 0) c.DrawRectangle(Ink(color), null, new Rect(x, y, w, h), r, r);
    }
    public static void Label(DrawingContext c, string s, double x, double y, double size = 12, string color = Text, bool bold = false, double width = 0)
    {
        var t = new FormattedText(s, CultureInfo.CurrentCulture, FlowDirection.LeftToRight,
        new Typeface("Inter, Segoe UI", FontStyle.Normal, bold ? FontWeight.SemiBold : FontWeight.Normal), size, Ink(color));
        if (width > 0) t.MaxTextWidth = width;
        c.DrawText(t, new Point(x, y - t.Height / 2));
    }
}

sealed class Overview(StudioSession s, Action refresh, Action stop, Action<string> message, Action<int, int> copilot) : Control
{
    int selectTrack = -1, selectStart, selectEnd;
    int AtBar(double x) => Math.Clamp((int)((x - Left) / Scale) / s.Song.Bar, 0, s.Length - 1);
    int dragging = -1, insertion;
    double anchor;
    bool moved;
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        if (selectTrack >= 0)
        {
            selectEnd = AtBar(e.GetPosition(this).X);
            InvalidateVisual(); return;
        }
        if (dragging < 0) return;
        var x = e.GetPosition(this).X;
        if (!moved && Math.Abs(x - anchor) < 5) return;
        moved = true;
        var ticks = s.Song.Markers().Select(m => m.Tick).Append(s.Song.End).ToArray();
        insertion = Enumerable.Range(0, ticks.Length).MinBy(i => Math.Abs(x - Left - ticks[i] * Scale));
        InvalidateVisual();
    }
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        if (selectTrack >= 0)
        {
            var p = e.GetPosition(this);
            int source = selectTrack;
            selectTrack = -1; e.Pointer.Capture(null);
            if (p.X >= Left && new Rect(Bounds.Size).Contains(p))
            {
                selectEnd = AtBar(p.X);
                int first = Math.Min(selectStart, selectEnd) * s.Song.Bar;
                int end = (Math.Max(selectStart, selectEnd) + 1) * s.Song.Bar;
                s.Choose(source, first); refresh(); copilot(first, end);
            }
            return;
        }
        if (dragging < 0) return;
        int from = dragging;
        dragging = -1;
        var pos = e.GetPosition(this);
        e.Pointer.Capture(null);
        if (pos.X >= Left - 5 && pos.X <= Bounds.Width + 5 && pos.Y >= 0 && pos.Y < Bounds.Height)
        {
            try
            {
                if (moved)
                {
                    if (s.MoveSection(from, insertion)) message("Секция перенесена на всех дорожках. Ctrl+Z вернёт прежний порядок.");
                }
                else s.Choose(s.Index, s.Song.Markers().ElementAt(from).Tick);
            }
            catch (Exception ex) { message(ex.Message); }
        }
        refresh();
    }
    protected override void OnPointerCaptureLost(PointerCaptureLostEventArgs e) { selectTrack = -1; dragging = -1; InvalidateVisual(); }
    const int Header = 44, Left = 204;
    double Row => (Bounds.Height - Header) / (s.Song.Tracks.Count - 1);
    double Scale => (Bounds.Width - Left) / s.Song.End;
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        var p = e.GetPosition(this);
        int i = 1 + (int)Math.Floor((p.Y - Header) / Row);
        if (p.X >= Left && i > 0 && i < s.Song.Tracks.Count && e.KeyModifiers.HasFlag(KeyModifiers.Shift) && e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
        {
            stop(); selectTrack = i; selectStart = selectEnd = AtBar(p.X);
            e.Pointer.Capture(this); e.Handled = true; InvalidateVisual(); return;
        }
        if (p.X >= Left && p.Y < 22 && e.GetCurrentPoint(this).Properties.IsLeftButtonPressed)
        {
            dragging = s.Song.Markers().Count(m => m.Tick * Scale <= p.X - Left) - 1;
            if (dragging >= 0)
            {
                stop(); anchor = p.X; moved = false;
                e.Pointer.Capture(this); e.Handled = true;
                message("Перетащите секцию к границе между блоками. Отпустите за пределами аранжировки для отмены.");
                return;
            }
        }
        if (p.X >= Left)
        {
            int tick = (int)((p.X - Left) / Scale);
            int bar = tick / s.Song.Bar;
            s.Choose(i < 1 ? s.Index : Math.Min(i, s.Song.Tracks.Count - 1), bar * s.Song.Bar);
        }
        else if (i > 0 && i < s.Song.Tracks.Count)
        {
            if (p.X >= 178) s.Solo = s.Solo == i ? -1 : i;
            else if (p.X >= 153) { if (!s.Mute.Add(i)) s.Mute.Remove(i); }
            else s.Choose(i, s.Cursor);
        }
        refresh();
        e.Handled = true;
    }

    public override void Render(DrawingContext c)
    {
        double w = Bounds.Width, h = Bounds.Height;
        if (w <= Left || h < Header || s.Song == null) return;
        Box(c, Bg, 0, 0, w, h);
        Box(c, SurfaceColor, 0, 0, Left, h);
        Label(c, "ПАРТИИ", 15, 22, 11, Muted, true);
        Label(c, (s.Song.Tracks.Count - 1).ToString(), 83, 22, 11, Accent, true);
        var marks = s.Song.Markers().ToList();
        if (marks.Count == 0) marks.Add((0, "Трек"));
        int total = s.Song.End / s.Song.Bar;
        for (int j = 0; j < total; j += total <= 16 ? 1 : Math.Max(4, 4 * (int)Math.Ceiling(total / 200d)))
        {
            double x = Left + j * s.Song.Bar * Scale;
            Box(c, j % 8 == 0 ? "#313C40" : "#20282B", x, 23, 1, h - 23);
            if (total <= 16 || j % 8 == 0 || s.Song.Bar * Scale * 4 > 42) Label(c, (j + 1).ToString(), x + 5, 33, 10, Muted);
        }
        for (int m = 0; m < marks.Count; m++)
        {
            var (start, title) = marks[m];
            int end = m + 1 < marks.Count ? marks[m + 1].Tick : s.Song.End;
            double x = Left + start * Scale, len = (end - start) * Scale;
            string hue = title switch { "Chorus" => Mint, "Drop" => "#F5AE83", "Build" => "#F69FC0", "Verse" => "#87B6FB", _ => Accent };
            Box(c, Fade(hue, "24"), x, 0, len - 1, 22);
            using (c.PushClip(new Rect(x, 0, Math.Max(1, len - 1), 22)))
                Label(c, len < 20 ? "" : len < 32 ? Ru(title)[..1] : len < 50 ? Ru(title)[..Math.Min(3, Ru(title).Length)] : Ru(title), x + 5, 11, 11, hue, true);
        }
        for (int i = 1; i < s.Song.Tracks.Count; i++)
        {
            var track = s.Song.Tracks[i];
            string hue = Hue(i);
            double y = Header + (i - 1) * Row, cy = y + Row / 2;
            if (s.Index == i)
            {
                Box(c, Fade(hue, "1B"), 0, y, w, Row);
                Box(c, hue, 0, y, 3, Row);
            }
            Box(c, Edge, 0, y, w, .75);
            Box(c, hue, 13, cy - 5, 4, 10, 2);
            using (c.PushClip(new Rect(24, y, 127, Row))) Label(c, (s.Song.Pinned.Contains(i) ? "◆ " : "") + Ru(track.Name), 26, cy, 12.5, s.Index == i ? hue : Text, s.Index == i);
            foreach (var (x, txt, on, col) in new[] { (154, "M", s.Mute.Contains(i), "#F7AE72"), (178, "S", s.Solo == i, Mint) })
            {
                Box(c, on ? col : "#2B3338", x, cy - 9, 19, 18, 4);
                Label(c, txt, x + 5, cy, 10, on ? Bg : Muted, true);
            }
            if (track.Notes.Count == 0) continue;
            int min = track.Notes.Min(n => n.Pitch), max = track.Notes.Max(n => n.Pitch);
            using var opacity = c.PushOpacity(s.Audible(i) ? 1 : .22);
            var cuts = s.Boundaries(track);
            foreach (var group in track.Notes.GroupBy(n =>
            {
                int ix = Array.BinarySearch(cuts, n.Start / s.Song.Bar); return ix < 0 ? ~ix - 1 : ix;
            }))
            {
                double x = Left + cuts[group.Key] * s.Song.Bar * Scale;
                double length = (cuts[group.Key + 1] - cuts[group.Key]) * s.Song.Bar * Scale;
                Box(c, Fade(hue, s.Index == i ? "54" : "2B"), x + 1, y + 2, length - 2, Row - 4, 3);
                Box(c, Fade(hue, "8D"), x + 1, y + 2, 1.5, Row - 4, 1);
                foreach (var n in group)
                {
                    double dy = max == min ? 0 : (.5 - (n.Pitch - min) / (double)(max - min)) * (Row - 11);
                    Box(c, hue, Left + n.Start * Scale, cy + dy - 1, Math.Max(1.45, (n.End - n.Start) * Scale), Math.Clamp(Row * .075, 2, 5), 1);
                }
            }
        }
        if (selectTrack >= 0)
        {
            double x = Left + Math.Min(selectStart, selectEnd) * s.Song.Bar * Scale;
            double y = Header + (selectTrack - 1) * Row;
            double length = (Math.Abs(selectStart - selectEnd) + 1) * s.Song.Bar * Scale;
            Box(c, Fade(Mint, "60"), x, y, length, Row, 3);
            c.DrawRectangle(null, new Pen(Ink(Mint), 2), new Rect(x, y, length, Row), 3, 3);
        }
        if (dragging >= 0 && moved)
        {
            var edges = marks.Select(m => m.Tick).Append(s.Song.End).ToArray();
            Box(c, "#35FFB477", Left + edges[dragging] * Scale, 0, (edges[dragging + 1] - edges[dragging]) * Scale, h);
            double target = Left + edges[insertion] * Scale;
            Box(c, Accent, target - 2, 0, 4, h);
            Box(c, Accent, target - 5, 0, 10, 8, 2);
        }
        double areaX = Left + s.Page * s.Song.Bar * Scale;
        c.DrawRectangle(null, new Pen(Ink("#86FFFFFF"), 1), new Rect(areaX, Header, Math.Min(w - areaX, s.Bars * s.Song.Bar * Scale), h - Header - 1));
        double pos = Left + s.Cursor * Scale;
        Box(c, Mint, pos, 22, 1.6, h - 22);
        Box(c, Mint, pos - 3, 22, 7, 6, 2);
    }
}

sealed class Piano(StudioSession s, Action refresh, Action stop, Action<string> message) : Control
{
    internal readonly HashSet<int> Layers = [];
    internal bool SelectLayer(int pitch, int tick)
    {
        foreach (int i in Layers.OrderDescending())
        {
            if (i == s.Index || i < 1 || i >= s.Song.Tracks.Count) continue;
            var hit = s.Song.Tracks[i].Notes.LastOrDefault(n => n.Pitch == pitch && tick >= n.Start && tick < n.End);
            if (hit == null) continue;
            Layers.Add(s.Index);
            int page = s.Page, top = s.Top;
            s.Choose(i, tick); s.Page = page; s.Top = top; s.Selected = hit;
            refresh(); return true;
        }
        return false;
    }
    const int Left = 64, Header = 24, Rows = 15;
    double Row => (Bounds.Height - Header) / Rows;
    double Scale => (Bounds.Width - Left) / (s.Bars * s.Song.Bar);
    double X(int tick) => Left + (tick - s.Page * s.Song.Bar) * Scale;
    int Tick(double x) => s.Page * s.Song.Bar + (int)Math.Round((x - Left) / Scale / s.Step) * s.Step;
    int Key(double y) => Math.Clamp(s.Top - (int)Math.Floor((y - Header) / Row), 0, 127);
    Tone? original, ghost;
    Point origin;
    bool resize;
    public void Commit(Tone? from, Tone? to)
    {
        try { s.Change(from, to); refresh(); }
        catch (Exception e) { message(e.Message); }
    }
    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        if (e.KeyModifiers.HasFlag(KeyModifiers.Shift))
        {
            s.Page = Math.Clamp(s.Page - Math.Sign(e.Delta.Y), 0, Math.Max(0, s.Song.End / s.Song.Bar - s.Bars));
        }
        else s.Top = Math.Clamp(s.Top + Math.Sign(e.Delta.Y) * 2, 14, 127);
        refresh(); e.Handled = true;
    }
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        stop(); Focus();
        var p = origin = e.GetPosition(this);
        if (p.X < Left) return;
        int tick = Math.Clamp(Tick(p.X), 0, s.Song.End - s.Step);
        if (p.Y < Header) { s.Cursor = tick; refresh(); return; }
        int pitch = Key(p.Y);
        if (e.KeyModifiers.HasFlag(KeyModifiers.Alt))
        {
            SelectLayer(pitch, s.Page * s.Song.Bar + (int)((p.X - Left) / Scale)); e.Handled = true; return;
        }
        var hit = s.Part.Notes.LastOrDefault(n => n.Pitch == pitch && p.X >= X(n.Start) - 1 && p.X <= X(n.End) + 1);
        if (e.GetCurrentPoint(this).Properties.IsRightButtonPressed)
        {
            if (hit != null) Commit(hit, null);
            return;
        }
        if (e.KeyModifiers.HasFlag(KeyModifiers.Control))
        {
            if (hit == null) s.Selected = null;
            else if (!s.Selection.Add(hit)) s.Selection.Remove(hit);
            refresh(); e.Handled = true; return;
        }
        original = hit;
        resize = hit == null || p.X > X(hit.End) - Math.Min(7, (hit.End - hit.Start) * Scale * .4);
        ghost = hit ?? new Tone(tick, tick + s.Step, pitch, 90, s.Part.Channel);
        s.Selected = hit;
        e.Pointer.Capture(this);
        refresh();
        e.Handled = true;
    }
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        if (ghost == null) return;
        var p = e.GetPosition(this);
        if (Math.Abs(p.X - origin.X) < 3 && Math.Abs(p.Y - origin.Y) < 3) return;
        if (resize) ghost = ghost with { End = Math.Clamp(Tick(p.X), ghost.Start + 1, s.Song.End) };
        else if (original != null)
        {
            int length = original.End - original.Start;
            int tick = Math.Clamp(original.Start + Tick(p.X) - Tick(origin.X), 0, s.Song.End - length);
            ghost = original with { Start = tick, End = tick + length, Pitch = Key(p.Y) };
        }
        InvalidateVisual();
    }
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        if (ghost == null) return;
        var a = original; var b = ghost; ghost = original = null;
        e.Pointer.Capture(null); Commit(a, b); InvalidateVisual();
    }
    protected override void OnPointerCaptureLost(PointerCaptureLostEventArgs e) { ghost = original = null; InvalidateVisual(); }
    public override void Render(DrawingContext c)
    {
        double w = Bounds.Width, h = Bounds.Height;
        if (s.Song == null || w <= Left || h < Header) return;
        Box(c, SurfaceColor, 0, 0, w, h);
        for (int j = 0; j < Rows; j++)
        {
            int pitch = s.Top - j;
            bool black = pitch % 12 is 1 or 3 or 6 or 8 or 10;
            double y = Header + j * Row;
            Box(c, black ? "#121619" : "#1C2226", Left, y, w - Left, Row - .7);
            Box(c, black ? "#242B2F" : "#363F44", 0, y, Left - 2, Row - .7);
            if (pitch % 12 == 0 || !black || Row >= 17) Label(c, Pitch(pitch), 16, y + Row / 2, 10.5, pitch % 12 == 0 ? Mint : Muted, true);
        }
        for (int j = 0; j < s.Bars * s.Song.Bar; j += s.Step)
        {
            double x = Left + j * Scale;
            Box(c, j % s.Song.Bar == 0 ? "#546166" : j % s.Song.Ppq == 0 ? "#394449" : "#262E32", x, Header, 1, h - Header);
            if (j % s.Song.Bar == 0) Label(c, (s.Page + 1 + j / s.Song.Bar).ToString(), x + 6, 11, 11, Muted, true);
        }
        using var clip = c.PushClip(new Rect(Left, Header, w - Left, h - Header));
        void Draw(Tone n, bool selected)
        {
            if (n.Pitch > s.Top || n.Pitch <= s.Top - Rows || X(n.End) < Left || X(n.Start) > w) return;
            double x = X(n.Start), y = Header + (s.Top - n.Pitch) * Row;
            double length = Math.Max(3, X(n.End) - x - 1);
            string hue = selected ? "#FFFFFF" : Hue(s.Index);
            Box(c, hue, x, y + 1, length, Row - 2, 3);
            Box(c, "#55000000", x + 1, y + Row - 4, (length - 2) * n.Velocity / 127, 2, 1);
            if (length > 34 && Row > 13) Label(c, Pitch(n.Pitch), x + 5, y + Row / 2, 10, Bg, true);
        }
        foreach (int i in Layers.Order())
        {
            if (i == s.Index || i < 1 || i >= s.Song.Tracks.Count) continue;
            foreach (var n in s.Song.Tracks[i].Notes)
            {
                if (n.Pitch > s.Top || n.Pitch <= s.Top - Rows || X(n.End) < Left || X(n.Start) > w) continue;
                double y = Header + (s.Top - n.Pitch) * Row;
                double length = Math.Max(2, X(n.End) - X(n.Start) - 1);
                Box(c, Fade(Hue(i), "65"), X(n.Start), y + 2, length, Math.Max(2, Row - 4), 2);
                Box(c, Hue(i), X(n.Start), y + 2, Math.Min(3, length), Math.Max(2, Row - 4));
            }
        }
        foreach (var n in s.Part.Notes) if (n != original) Draw(n, s.Selection.Contains(n));
        if (ghost != null) Draw(ghost, true);
        Box(c, Mint, X(s.Cursor), Header, 1.5, h - Header);
    }
}

