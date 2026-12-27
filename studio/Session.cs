using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;


namespace BardStudio;

public record Tone(int Start, int End, int Pitch, int Velocity, int Channel, int Release = 0, string Voice = "");
public record Part(string Name, List<Tone> Notes, List<JsonElement> Events, int End, string Role)
{
    public int[]? Cuts { get; init; }
    public Dictionary<string, Knot[]> Curves { get; init; } = new();
    [JsonIgnore] public int Program => Events.FirstOrDefault(e => e.GetProperty("type").GetString() == "program_change") is { ValueKind: JsonValueKind.Object } e ? e.GetProperty("program").GetInt32() : 0;
    [JsonIgnore] public int Channel => Notes.FirstOrDefault()?.Channel ?? (Role == "drums" ? 9 : Events.FirstOrDefault(e => e.TryGetProperty("channel", out _)) is { ValueKind: JsonValueKind.Object } ev ? ev.GetProperty("channel").GetInt32() : 0);
}
public record PluginPatch(string File, string? Name, bool Instrument, bool Bypass, Dictionary<string, double> Values, Guid Id = default);
public record ChannelMix(int Level = 85, int Pan = 0, int Echo = 0, string Instrument = "auto", PluginPatch[]? Plugins = null, SampleData? Sample = null, int Low = 0, int Mid = 0, int High = 0, int Compression = 0);
public record Song(int Version, int Ppq, List<Part> Tracks, int Pickup)
{
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public JsonElement? Realism55 { get; init; }
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] public HookReport? HookComposer { get; init; }
    public HashSet<int> Pinned { get; init; } = new();
    public Dictionary<int, ChannelMix> StudioMix { get; init; } = new();
    static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
    [JsonIgnore] public int Bar => Ppq * 4;
    [JsonIgnore] public int End => Tracks.Max(t => t.End);
    [JsonIgnore] public int Tempo => Tracks[0].Events.First(e => e.GetProperty("type").GetString() == "set_tempo").GetProperty("tempo").GetInt32();
    [JsonIgnore] public int Bpm => (int)Math.Round(60000000.0 / Tempo);
    public IEnumerable<(int Tick, string Label)> Markers() => Tracks[0].Events.Where(e => e.GetProperty("type").GetString() == "marker").Select(e => (e.GetProperty("time").GetInt32(), e.GetProperty("text").GetString()!));
    public static Song Blank()
    {
        int end = 96 * 1920;
        List<JsonElement> events = [JsonSerializer.SerializeToElement(new { type = "set_tempo", time = 0, tempo = 454545 }), JsonSerializer.SerializeToElement(new { type = "time_signature", time = 0, numerator = 4, denominator = 4 })];
        return new(1, 480, [new("Arrangement", [], events, end, "unknown"), new("Lead", [], [], end, "lead")], 0);
    }
    public static Song Load(string path)
    {
        var s = JsonSerializer.Deserialize<Song>(File.ReadAllText(path), Json)!;
        if (s.StudioMix?.Values.Any(m => m?.Plugins?.Any(p => p == null || string.IsNullOrEmpty(p.File) || p.Values == null || p.Values.Values.Any(v => v is < 0 or > 1)) == true) == true)
            throw new InvalidDataException("Проверьте сохранённые параметры плагинов.");
        if (s.StudioMix == null || s.StudioMix.Values.Any(m => m == null || m.Level is < 0 or > 120 || m.Pan is < -100 or > 100 || m.Echo is < 0 or > 100 || m.Low is < -12 or > 12 || m.Mid is < -12 or > 12 || m.High is < -12 or > 12 || m.Compression is < 0 or > 100) || s.Version != 1 || s.Ppq != 480 || s.Tracks.Count < 2 || s.Tracks[0].Notes.Count != 0 || s.End <= 0 || s.End % s.Bar != 0 || s.Tempo <= 0 || s.Tracks.SelectMany(t => t.Events).Count(e => e.GetProperty("type").GetString() == "set_tempo") != 1 ||
          s.Tracks.SelectMany(t => t.Events).Any(e => e.GetProperty("type").GetString() == "time_signature" && (e.GetProperty("numerator").GetInt32() != 4 || e.GetProperty("denominator").GetInt32() != 4)) ||
          s.Tracks.SelectMany(t => t.Notes).Any(n => n.Start < 0 || n.End <= n.Start || n.End > s.End || n.Pitch is < 0 or > 127 || n.Channel is < 0 or > 15 || n.Velocity is < 1 or > 127))
            throw new InvalidDataException("Нужен проект Bard modern, размер 4/4 и PPQ 480.");
        if (s.Tracks.Any(t => t.Curves == null || t.Curves.Any(kv => kv.Value == null || kv.Value.Any(p => p.Tick < 0 || p.Tick > s.End || !double.IsFinite(p.Value) || p.Value < StudioSession.MinValue(kv.Key) || p.Value > StudioSession.MaxValue(kv.Key)))) ||
          s.StudioMix.Values.Any(m => m.Sample is { } x && (x.Root is < 0 or > 127 || x.Channels is < 1 or > 2 || x.Pcm == null || x.Pcm.Length == 0 || x.Pcm.Length > 2646000 * x.Channels || x.Pcm.Length % (x.Channels * 2) != 0)))
            throw new InvalidDataException("Проверьте семплы и точки автоматизации.");
        if (s.Pinned == null || s.Pinned.Any(i => i < 1 || i >= s.Tracks.Count)) throw new InvalidDataException("Некорректное закрепление партий.");
        return s;
    }
    public void Save(string path)
    {
        string temp = path + "." + Guid.NewGuid() + ".tmp";
        try { File.WriteAllText(temp, JsonSerializer.Serialize(this, Json)); File.Move(temp, path, true); }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }
}

public partial class StudioSession
{
    public Song Song { get; private set; } = null!;
    public int Index = 1;
    public Part Part => Song.Tracks[Index];
    public HashSet<Tone> Selection = new();
    public Tone? Selected
    {
        get => Selection.FirstOrDefault();
        set { Selection.Clear(); if (value != null) Selection.Add(value); }
    }
    public int Revision => revision;
    readonly Dictionary<int, List<PluginSlot>> racks = new();
    public List<PluginSlot> Rack(int index)
    {
        if (!racks.TryGetValue(index, out var rack)) racks[index] = rack = [];
        return rack;
    }
    public void StoreRack(int i)
    {
        SetMix(i, Mix(i) with { Plugins = Rack(i).Select(x => new PluginPatch(x.Filename, x.Name, x.Instrument, x.Bypass, new(x.Values), x.Id)).ToArray() });
    }
    public ChannelMix Mix(int i) => Song.StudioMix.GetValueOrDefault(i) ?? new();
    public void SetMix(int i, ChannelMix m)
    {
        if (Mix(i) == m) return;
        Song.StudioMix[i] = m;
    }
    Dictionary<int, ChannelMix> savedMix = new();
    Tone[] clipboard = [];
    public void Copy() => clipboard = Selection.OrderBy(n => n.Start).ToArray();
    public void Paste()
    {
        if (clipboard.Length == 0) throw new InvalidOperationException("Сначала выделите ноты и нажмите Ctrl+C.");
        int shift = Cursor - clipboard[0].Start;
        Replace([], clipboard.Select(n => n with { Start = n.Start + shift, End = n.End + shift, Channel = Part.Channel }).ToArray());
    }
    public void Transform(Func<Tone, Tone> map) => Replace(Selection.ToArray(), Selection.Select(map).ToArray());
    public void Delete() => Replace(Selection.ToArray(), []);

    public int Cursor;
    public int Page;
    public int Bars = 4;
    public int Top = 81;
    public int Step = 120;
    public HashSet<int> Mute = new();
    public int Solo = -1;
    public bool Audible(int i) => Solo > 0 ? Solo == i : !Mute.Contains(i);
    HashSet<int> savedPins = [];
    public bool Dirty => !savedPins.SetEquals(Song.Pinned) || revision != saved || !savedMix.OrderBy(x => x.Key).SequenceEqual(Song.StudioMix.OrderBy(x => x.Key));
    int revision, saved, serial;
    public void MarkSaved() { savedPins = new(Song.Pinned); saved = revision; savedMix = new(Song.StudioMix); }
    record Edit(int Track, Tone[] From, Tone[] To, int Before, int After, List<Part>? Old = null, List<Part>? New = null, int Start = 0, int Destination = 0, bool Stationary = false)
    {
        public Dictionary<int, ChannelMix?>? PreviousMix, NextMix;
        public ChannelMix? ExtraMix;
        public List<PluginSlot>? ExtraRack;
    }
    readonly Stack<Edit> past = new(), future = new();
    public bool CanUndo => past.Count > 0;
    public bool CanRedo => future.Count > 0;
    public void Open(Song song)
    {
        Loads.Clear(); Frozen.Clear(); Song = song; savedPins = new(song.Pinned); ResetArrangementBaseline(); ResetMixBaseline(); racks.Clear(); savedMix = new(song.StudioMix);
        foreach (var (ch, mix) in song.StudioMix)
            foreach (var patch in mix.Plugins ?? [])
                Rack(ch).Add(new PluginSlot("", patch.Instrument, new()) { Id = patch.Id == default ? Guid.NewGuid() : patch.Id, Name = patch.Name, Filename = patch.File, Bypass = patch.Bypass, Values = new(patch.Values) });
        Mute.Clear(); Solo = -1; past.Clear(); future.Clear(); saved = revision = serial = 0;
        int track = song.Tracks.FindIndex(t => t.Role == "lead");
        if (track < 1) track = 1;
        int start = song.Markers().FirstOrDefault(m => m.Label == "Drop").Tick;
        Choose(track, start);
    }
    public void Choose(int index, int tick)
    {
        Index = index; Selected = null; Cursor = Math.Clamp(tick, 0, Song.End - 1);
        Page = Math.Clamp(Cursor / Song.Bar, 0, Math.Max(0, Song.End / Song.Bar - Bars));
        Center();
    }
    public void Center()
    {
        var local = Part.Notes.Where(n => n.Start >= Page * Song.Bar && n.Start < (Page + Bars) * Song.Bar).ToArray();
        var pitches = (local.Length == 0 ? Part.Notes.ToArray() : local).Select(n => n.Pitch);
        Top = Math.Clamp((int)Math.Round(pitches.DefaultIfEmpty(64).Average()) + 7, 14, 127);
    }
    public void Change(Tone? from, Tone? to)
    {
        if (from == to) return;
        Replace(from == null ? [] : [from], to == null ? [] : [to]);
    }
    public void Replace(Tone[] from, Tone[] to)
    {
        if (from.Length == 0 && to.Length == 0) return;
        if (to.Any(t => t.Start < 0 || t.End > Song.End || t.End <= t.Start || t.Pitch is < 0 or > 127 || t.Velocity is < 1 or > 127))
            throw new InvalidOperationException("Ноты выходят за границы проекта.");
        var removed = from.ToHashSet();
        var added = to.ToHashSet();
        foreach (var group in Part.Notes.Where(n => !removed.Contains(n)).Concat(to).GroupBy(n => (n.Pitch, n.Channel)))
        {
            Tone? last = null;
            foreach (var n in group.OrderBy(n => n.Start))
            {
                if (last != null && last.End > n.Start && (added.Contains(last) || added.Contains(n)))
                    throw new InvalidOperationException("Ноты одной высоты пересекаются. Выберите свободное место.");
                last = n;
            }
        }
        var edit = new Edit(Index, from, to, revision, ++serial);
        Apply(edit, true); past.Push(edit); future.Clear();
    }
    void Apply(Edit e, bool forward)
    {
        if ((forward ? e.NextMix : e.PreviousMix) is { } changes)
            foreach (var (index, mix) in changes)
            {
                var src = (forward ? e.PreviousMix : e.NextMix)![index] ?? new();
                var dst = mix ?? new();
                var now = Mix(index);
                // Keep unrelated manual edits made after applying the proposal.
                var updated = now with
                {
                    Instrument = now.Instrument == src.Instrument ? dst.Instrument : now.Instrument,
                    Level = now.Level == src.Level ? dst.Level : now.Level,
                    Low = now.Low == src.Low ? dst.Low : now.Low,
                    High = now.High == src.High ? dst.High : now.High,
                    Compression = now.Compression == src.Compression ? dst.Compression : now.Compression,
                    Echo = now.Echo == src.Echo ? dst.Echo : now.Echo
                };
                if (mix == null && updated == new ChannelMix()) Song.StudioMix.Remove(index); else Song.StudioMix[index] = updated;
            }
        if (e.Old != null)
        {
            if (e.New!.Count > e.Old.Count)
            {
                int extra = e.Old.Count;
                if (!forward)
                {
                    e.ExtraMix = Song.StudioMix.GetValueOrDefault(extra);
                    Song.StudioMix.Remove(extra);
                    if (racks.Remove(extra, out var rack)) e.ExtraRack = rack;
                    Mute.Remove(extra);
                    if (Solo == extra) Solo = -1;
                }
                else
                {
                    if (e.ExtraMix != null) Song.StudioMix[extra] = e.ExtraMix;
                    if (e.ExtraRack != null) racks[extra] = e.ExtraRack;
                }
            }
            Song = Song with { Tracks = forward ? e.New! : e.Old };
            revision = forward ? e.After : e.Before;
            if (e.Stationary && Index == e.Track) return;
            Choose(e.Track, forward ? e.Destination : e.Start);
            return;
        }
        var (a, b) = forward ? (e.From, e.To) : (e.To, e.From);
        var n = b.FirstOrDefault() ?? a.First();
        if (Index != e.Track || (a.Length + b.Length < 100 && (n.Start < Page * Song.Bar || n.Start >= (Page + Bars) * Song.Bar))) Choose(e.Track, n.Start);
        var removed = a.ToHashSet();
        Part.Notes.RemoveAll(removed.Contains);
        Part.Notes.AddRange(b);
        Part.Notes.Sort((x, y) => x.Start == y.Start ? x.Pitch.CompareTo(y.Pitch) : x.Start.CompareTo(y.Start));
        Selection = b.ToHashSet();
        revision = forward ? e.After : e.Before;
    }
    public void History(bool undo)
    {
        if ((undo ? past : future).TryPop(out var e)) { Apply(e, !undo); (undo ? future : past).Push(e); }
    }
}

public partial record Recipe(int Genre, int Tempo, int Key, int Mode, int Bars, int Seed, int Feel, int Swing)
{
    public static readonly string[] Modes = ["minor", "major", "dorian", "phrygian", "mixolydian"];
    public static readonly int[] Scales = Catalog.Select(p => Array.IndexOf(Modes, p.scale)).ToArray();
    public static readonly string[] Keys = ["До", "До♯", "Ре", "Ре♯", "Ми", "Фа", "Фа♯", "Соль", "Соль♯", "Ля", "Ля♯", "Си"];
    public Recipe Parse(string prompt)
    {
        var s = prompt.ToLowerInvariant().Replace("ё", "е").Replace("драм-энд-бэйс", "днб").Replace("драм-н-басс", "днб").Replace("драм энд бейс", "днб");
        bool Has(string pattern) => Regex.IsMatch(s, pattern);
        int Get(string pattern, int fallback, int min, int max)
        {
            var m = Regex.Match(s, pattern);
            return m.Success ? Math.Clamp(int.Parse(m.Groups[1].Value), min, max) : fallback;
        }
        int g = GenreIndex(s);
        int bpm = Get(@"\b(\d{2,3})\s*(?:bpm|бпм|удар|уд/)", Get(@"(?:темп|bpm|бпм)\s*[:=]?\s*(\d{2,3})", g < 0 ? Tempo : Tempos[g], 40, 220), 40, 220);
        int mode = Has("минор|minor") ? 0 : Has("мажор|major") ? 1 : Has("дорий") ? 2 : Has("фригий") ? 3 : Has("миксолидий") ? 4 : g < 0 ? Mode : Scales[g];
        var key = Regex.Match(s, @"\b(до|ре|ми|фа|соль|ля|си|[a-g])(?:[ -]?(#|♯|диез|бемоль|♭|b))?(?=[ -]*(?:минор|мажор|major|minor|дорий|фригий|миксолидий))");
        int k = Key;
        if (key.Success)
        {
            string[] names = ["до", "ре", "ми", "фа", "соль", "ля", "си", "c", "d", "e", "f", "g", "a", "b"];
            int[] degrees = [0, 2, 4, 5, 7, 9, 11];
            k = (degrees[Array.IndexOf(names, key.Groups[1].Value) % 7] + 12 + (key.Groups[2].Value switch { "" => 0, "бемоль" or "♭" or "b" => -1, _ => 1 })) % 12;
        }
        int bars = Get(@"\b(\d{1,3})\s*такт", Bars, 64, 256);
        int minutes = Get(@"\b(\d{1,2})\s*мин(?:ут|\b)", 0, 1, 25);
        if (minutes > 0) bars = Math.Clamp((int)Math.Round(minutes * bpm / 4.0), 64, 256);
        int swing = Get(@"(?:свинг|swing)\s*[:=]?\s*(\d{2})", Has("без свинга|строго по сетке") ? 50 : Swing, 50, 66);
        return new(g < 0 ? Genre : g, bpm, k, mode, 4 * ((bars + 2) / 4), Get(@"(?:seed|зерно|сид|номер варианта|вариант)\s*[:=]?\s*(\d{1,8})", Seed, 0, 99999999),
            Has("живое|живой|выразительн") ? 80 : Has("строго по сетке") ? 0 : Feel, swing);
    }
    public string[] Arguments(string dir) => ["-m", "bard.modern", dir, "--genre", Genres[Genre], "--bpm", Tempo.ToString(), "--tonic", Key.ToString(), "--scale", Modes[Mode], "--bars", Bars.ToString(), "--seed", Seed.ToString(), "--feel", (Feel / 100d).ToString(System.Globalization.CultureInfo.InvariantCulture), "--swing", Swing.ToString(), "--sound", "auto", "--arranger", "runs/arrangement-v2-final.pt", "--motif", "runs/motif-v1.pt"];
}

public static class Backend
{
    internal static double LastGeneration;
    internal static string Cpu = "balanced";
    public static string Python => File.Exists(Path.Combine(Root, "runtime", "python.exe")) ? Path.Combine(Root, "runtime", "python.exe") : Path.Combine(Root, ".venv", "Scripts", "python.exe");
    public static string Root => Ancestors(AppContext.BaseDirectory).FirstOrDefault(d => File.Exists(Path.Combine(d, "bard", "modern.py"))) ?? AppContext.BaseDirectory;
    static IEnumerable<string> Ancestors(string path) { for (var d = new DirectoryInfo(path); d != null; d = d.Parent) yield return d.FullName; }
    public static async Task Run(string[] args, CancellationToken ct)
    {
        var config = new ProcessStartInfo(Python) { WorkingDirectory = Root, UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true };
        config.Environment["BARD_CPU"] = Cpu;
        var limit = Cpu == "eco" ? "1" : Cpu == "fast" ? "4" : "2";
        foreach (var key in new[] { "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS" }) config.Environment[key] = limit;
        config.Environment["PYTHONUTF8"] = "1";
        foreach (var arg in args) config.ArgumentList.Add(arg);
        var timer = Stopwatch.StartNew();
        using var process = Process.Start(config)!;
        using var reg = ct.Register(() => { try { process.Kill(true); } catch (InvalidOperationException) { } });
        string error = await process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        ct.ThrowIfCancellationRequested();
        if (process.ExitCode == 0 && args.Contains("bard.modern")) LastGeneration = timer.Elapsed.TotalSeconds;
        if (process.ExitCode != 0) throw new InvalidOperationException(string.IsNullOrWhiteSpace(error) ? "Движок остановился. Проверьте выбранный плагин." : error.Trim().Split('\n').Last());
    }
}



