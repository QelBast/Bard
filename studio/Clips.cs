namespace BardStudio;

public record SampleData(string Name, int Channels, byte[] Pcm, int Root, bool OneShot = false);
public record Knot(int Tick, double Value);
public record Fragment(int Bars, Tone[] Notes);

public partial class StudioSession
{
    public static double MinValue(string key) => key == "pan" ? -100 : 0;
    public static double MaxValue(string key) => key switch { "level" => 120, "pan" or "echo" => 100, _ => 1 };
    public int Length => Song.End / Song.Bar;
    public int[] Boundaries(Part t) => (t.Cuts ?? Enumerable.Range(0, (Length + 3) / 4).Select(i => 4 * i).ToArray())
        .Append(0).Append(Length).Where(i => i >= 0 && i <= Length).Distinct().Order().ToArray();
    public (int First, int Last) Region(int bar)
    {
        int[] cuts = Boundaries(Part);
        bar = Math.Clamp(bar, 0, Length - 1);
        return (cuts.Last(i => i <= bar), cuts.First(i => i > bar));
    }

    void CommitTrack(Part track, int destination, bool stationary = false, int? length = null)
    {
        var tracks = Song.Tracks.ToList();
        tracks[Index] = track;
        if (length > Length)
        {
            if (length > 4096) throw new InvalidOperationException("Максимальная длина — 4096 тактов.");
            tracks = tracks.Select(t => t with { End = length.Value * Song.Bar }).ToList();
        }
        var edit = new Edit(Index, [], [], revision, ++serial, Song.Tracks, tracks, Cursor, destination * Song.Bar, stationary);
        Apply(edit, true); past.Push(edit); future.Clear();
    }

    public void SetCurve(string key, IEnumerable<Knot> points)
    {
        var curves = new Dictionary<string, Knot[]>(Part.Curves);
        var line = points.GroupBy(p => p.Tick).Select(g => g.Last()).OrderBy(p => p.Tick).ToArray();
        if (line.Length == 0) curves.Remove(key);
        else curves[key] = line;
        CommitTrack(Part with { Curves = curves }, Page, true);
    }

    public Fragment ReadClip(int bar)
    {
        var (first, last) = Region(bar);
        int a = first * Song.Bar, b = last * Song.Bar;
        return new(last - first, Part.Notes.Where(n => n.Start >= a && n.Start < b)
            .Select(n => n with { Start = n.Start - a, End = n.End - a }).ToArray());
    }
    public void Split(int bar)
    {
        if (bar <= 0 || bar >= Length || Boundaries(Part).Contains(bar)) throw new InvalidOperationException("Поставьте курсор внутри клипа.");
        int at = bar * Song.Bar;
        var notes = Part.Notes.SelectMany(n => n.Start < at && n.End > at ? new[] { n with { End = at }, n with { Start = at } } : [n]).OrderBy(n => n.Start).ToList();
        CommitTrack(Part with { Cuts = Boundaries(Part).Append(bar).Order().ToArray(), Notes = notes }, bar);
    }
    public void Join(int bar)
    {
        var (_, end) = Region(bar);
        if (end >= Length) throw new InvalidOperationException("Справа нет клипа.");
        CommitTrack(Part with { Cuts = Boundaries(Part).Where(i => i != end).ToArray() }, bar);
    }

    public void Place(Fragment clip, int first, int? remove = null, bool remap = false)
    {
        int last = first + clip.Bars;
        if (first < 0 || last > 4096 || clip.Bars < 1) throw new InvalidOperationException("Проверьте границы клипа.");
        var notes = Part.Notes.ToList();
        var cuts = Boundaries(Part).ToList();
        if (remove is int src)
        {
            var (a, b) = Region(src);
            notes.RemoveAll(n => n.Start >= a * Song.Bar && n.Start < b * Song.Bar);
        }
        var added = clip.Notes.Select(n => n with { Start = n.Start + first * Song.Bar, End = n.End + first * Song.Bar, Channel = remap ? Part.Channel : n.Channel }).ToList();
        if (notes.Any(n => n.Start >= first * Song.Bar && n.Start < last * Song.Bar))
            throw new InvalidOperationException("Здесь уже есть ноты. Выберите свободные такты или конец проекта.");
        foreach (var n in added)
            if (notes.Any(old => old.Pitch == n.Pitch && old.Channel == n.Channel && old.Start < n.End && old.End > n.Start))
                throw new InvalidOperationException("Нота пересекается с соседним клипом.");
        notes.AddRange(added);
        cuts.RemoveAll(i => i > first && i < last);
        cuts.Add(first); cuts.Add(last);
        int length = Math.Max(last, (notes.Select(n => n.End).DefaultIfEmpty().Max() + Song.Bar - 1) / Song.Bar);
        CommitTrack(Part with { Notes = notes.OrderBy(n => n.Start).ThenBy(n => n.Pitch).ToList(), Cuts = cuts.Distinct().Order().ToArray() }, first, false, length);
    }
    public void Trim(int bar, int end)
    {
        var (a, b) = Region(bar);
        if (end <= a || end == b) return;
        var f = ReadClip(a);
        Place(new(end - a, f.Notes.Where(n => n.Start < (end - a) * Song.Bar).Select(n => n with { End = Math.Min(n.End, (end - a) * Song.Bar) }).ToArray()), a, a);
    }
    public void Transpose(int bar, int amount)
    {
        var (a, b) = Region(bar);
        var f = ReadClip(a);
        var shifted = f.Notes.Select(n => n with { Pitch = n.Pitch + amount }).ToArray();
        if (shifted.Any(n => n.Pitch is < 0 or > 127)) throw new InvalidOperationException("Вышли за диапазон MIDI.");
        Place(new(b - a, shifted), a, a);
    }
    public void ClearClip(int bar)
    {
        var (a, b) = Region(bar);
        Place(new(b - a, []), a, a);
    }
}
