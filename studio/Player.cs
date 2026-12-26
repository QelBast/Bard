using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;

namespace BardStudio;

// The DSP process owns the audio clock. UI updates are written off the dispatcher.
public sealed class Player
{
    sealed class Stream
    {
        public required Process Process;
        public readonly Channel<string> Commands = Channel.CreateUnbounded<string>();
        public volatile int Position, Peak, Underruns, Cost;
        public volatile Dictionary<int, TrackLoad>? Loads;
        public volatile bool Finished;
        public string? Error;
    }
    readonly MidiPlayer midi = new();
    Stream? stream;
    int revision, cursor;
    List<Part>? previous;
    string? settings;
    string? path;
    public bool Playing => midi.Playing || stream is { Finished: false };
    public bool Live => stream != null;
    public string? Error => stream?.Error;
    public int Cost => stream?.Cost ?? 0;
    public int Peak => stream?.Peak ?? 0;
    public int Underruns => stream?.Underruns ?? 0;
    public static Dictionary<int, object> Channels(StudioSession s, int only = 0) =>
        Enumerable.Range(1, s.Song.Tracks.Count - 1).Where(i => only == 0 ? s.Audible(i) : i == only).ToDictionary(i => i, i =>
        {
            var m = s.Mix(i);
            var cache = only == 0 ? s.Frozen.GetValueOrDefault(i) : null;
            return (object)new
            {
                frozen = cache?.Path,
                cache_bytes = cache?.Bytes,
                level = m.Level,
                pan = m.Pan,
                echo = m.Echo,
                low = m.Low,
                mid = m.Mid,
                high = m.High,
                compression = m.Compression,
                instrument = m.Instrument,
                one_shot = m.Sample?.OneShot ?? false,
                root = m.Sample?.Root ?? 60,
                curves = s.Song.Tracks[i].Curves.ToDictionary(x => x.Key, x => x.Value.Select(k => new[] { (double)k.Tick, k.Value })),
                plugins = s.Rack(i).Where(p => p.Connected).Select(p => new { id = p.Id, path = p.Path, name = p.Name, bypass = p.Bypass, values = p.Values, defaults = p.Defaults }).ToArray()
            };
        });
    internal int[]? AuditionRange { get; set; }
    internal void Compare(StudioSession take, int[] targets)
    {
        if (stream is not { Finished: false } st || AuditionRange == null) throw new InvalidOperationException("Запустите прослушивание заново.");
        var notes = targets.ToDictionary(i => i, i => take.Song.Tracks[i].Notes.Select(n => new[] { n.Start, n.End, n.Pitch, n.Velocity, n.Channel }).ToArray());
        st.Commands.Writer.TryWrite(JsonSerializer.Serialize(new { notes, channels = Channels(take), loop = AuditionRange, seek = AuditionRange[0] }));
    }
    int[]? Range(StudioSession s, bool loop) => AuditionRange ?? (loop ? [s.Page * s.Song.Bar, Math.Min(s.Song.End, (s.Page + s.Bars) * s.Song.Bar)] : null);
    public void Start(StudioSession s, bool loop, bool silent = false)
    {
        Stop();
        if (!File.Exists(Backend.Python)) { midi.Start(s); return; }
        var info = new ProcessStartInfo(Backend.Python)
        {
            WorkingDirectory = Backend.Root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        info.Environment["PYTHONUTF8"] = "1";
        info.ArgumentList.Add("-m"); info.ArgumentList.Add("bard.live");
        if (silent) info.ArgumentList.Add("--silent");
        path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".bard");
        s.ValidateFrozen(true);
        s.Song.Save(path);
        revision = s.Revision; cursor = s.Cursor; previous = s.Song.Tracks;
        var process = Process.Start(info)!;
        var st = stream = new Stream { Process = process, Position = cursor };
        st.Commands.Writer.TryWrite(JsonSerializer.Serialize(new { safe = Backend.Cpu == "eco", file = path, channels = Channels(s), seek = cursor, loop = Range(s, loop) }));
        _ = Task.Run(() => Run(st));
    }
    static async Task Run(Stream st)
    {
        var p = st.Process;
        var errors = p.StandardError.ReadToEndAsync();
        async Task Send()
        {
            try
            {
                await foreach (var msg in st.Commands.Reader.ReadAllAsync())
                    await p.StandardInput.WriteLineAsync(msg);
            }
            catch (IOException) { }
        }
        var writer = Send();
        try
        {
            bool ended = false;
            while (await p.StandardOutput.ReadLineAsync() is { } line)
            {
                if (line.StartsWith("LOAD "))
                {
                    st.Loads = JsonSerializer.Deserialize<Dictionary<int, TrackLoad>>(line[5..], Taste.Options);
                    continue;
                }
                if (line == "END") ended = true;
                var parts = line.Split(' ');
                if (parts.Length == 5 && parts[0] == "POS" && int.TryParse(parts[1], out int t))
                {
                    st.Position = t; st.Peak = int.Parse(parts[2]); st.Underruns = int.Parse(parts[3]); st.Cost = int.Parse(parts[4]);
                }
            }
            await p.WaitForExitAsync();
            var error = (await errors).Trim();
            if (!ended) st.Error = error.Length == 0 ? "Аудиодвижок остановился. Проверьте устройство и плагины." : error.Split('\n').Last();
            else st.Position = 0;
        }
        catch (Exception e) { st.Error = e.Message; }
        finally { st.Commands.Writer.TryComplete(); await writer; st.Finished = true; p.Dispose(); }
    }
    public void Update(StudioSession s, bool loop)
    {
        if (stream is not { Finished: false } st) return;
        s.ValidateFrozen();
        var current = JsonSerializer.Serialize(new { channels = Channels(s), loop = Range(s, loop) });
        if (revision != s.Revision)
        {
            revision = s.Revision;
            IEnumerable<int> changed = previous == s.Song.Tracks ? [s.Index] : Enumerable.Range(1, s.Song.Tracks.Count - 1).Where(i => previous == null || !ReferenceEquals(previous[i].Notes, s.Song.Tracks[i].Notes)).ToArray();
            previous = s.Song.Tracks;
            var notes = changed.ToDictionary(i => i, i => s.Song.Tracks[i].Notes.Select(n => new[] { n.Start, n.End, n.Pitch, n.Velocity, n.Channel }));
            st.Commands.Writer.TryWrite(JsonSerializer.Serialize(new { notes, channels = Channels(s), end = s.Song.End, loop = Range(s, loop) }));
        }
        else if (current != settings) st.Commands.Writer.TryWrite(current);
        settings = current;
        if (cursor != s.Cursor)
        {
            cursor = s.Cursor;
            st.Commands.Writer.TryWrite(JsonSerializer.Serialize(new { seek = cursor }));
        }
    }
    public void Tick(StudioSession s)
    {
        if (stream is { } st) { s.Cursor = cursor = Math.Clamp(st.Position, 0, s.Song.End - 1); if (st.Loads is { } stats) s.Loads = stats; }
        else midi.Tick(s);
    }
    public void Stop()
    {
        midi.Stop();
        if (stream is { } st)
        {
            stream = null;
            st.Commands.Writer.TryComplete();
            try { if (!st.Finished) st.Process.Kill(true); } catch (InvalidOperationException) { }
        }
        if (path != null) { try { File.Delete(path); } catch (IOException) { } path = null; }
        settings = null; previous = null;
    }
}
