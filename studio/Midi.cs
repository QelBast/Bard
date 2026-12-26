using System.Buffers.Binary;
using System.Text;

namespace BardStudio;

// Type 1 MIDI writer for the event set used by bard.modern.
public static class Midi
{
    static void Delta(Stream stream, int value)
    {
        if (value is < 0 or > 0x0fffffff) throw new InvalidDataException("Некорректная позиция MIDI.");
        if (value >= 128) DeltaMore(stream, value >> 7);
        stream.WriteByte((byte)(value & 127));
    }
    static void DeltaMore(Stream stream, int value)
    {
        if (value >= 128) DeltaMore(stream, value >> 7);
        stream.WriteByte((byte)(128 | (value & 127)));
    }
    static byte[] Meta(byte type, string text)
    {
        using var data = new MemoryStream();
        var bytes = Encoding.UTF8.GetBytes(text);
        data.Write([255, type]); Delta(data, bytes.Length); data.Write(bytes); return data.ToArray();
    }
    static void WriteTrack(Stream file, Part track, bool level)
    {
        var events = new List<(int Tick, int Order, byte[] Data)> { (0, -2, Meta(3, track.Name)) };
        foreach (var e in track.Events)
        {
            int Number(string key) => e.GetProperty(key).GetInt32();
            var type = e.GetProperty("type").GetString();
            byte[] payload = type switch
            {
                "program_change" => [(byte)(192 + Number("channel")), (byte)Number("program")],
                "control_change" => [(byte)(176 + Number("channel")), (byte)Number("control"), (byte)Number("value")],
                "pitchwheel" => [(byte)(224 + Number("channel")), (byte)((8192 + Number("pitch")) & 127), (byte)((8192 + Number("pitch")) >> 7)],
                "aftertouch" => [(byte)(208 + Number("channel")), (byte)Number("value")],
                "polytouch" => [(byte)(160 + Number("channel")), (byte)Number("note"), (byte)Number("value")],
                "marker" => Meta(6, e.GetProperty("text").GetString()!),
                "set_tempo" => [255, 81, 3, (byte)(Number("tempo") >> 16), (byte)(Number("tempo") >> 8), (byte)Number("tempo")],
                "time_signature" => [255, 88, 4, 4, 2, 24, 8],
                _ => throw new InvalidDataException("Неподдерживаемое MIDI-событие: " + type)
            };
            events.Add((Number("time"), 0, payload));
        }
        if (track.Notes.Count > 0)
        {
            foreach (var point in track.Curves.GetValueOrDefault("bend39", []))
            {
                int value = Math.Clamp((int)Math.Round(point.Value * 16384), 0, 16383);
                events.Add((point.Tick, 0, [(byte)(224 + track.Channel), (byte)(value & 127), (byte)(value >> 7)]));
            }
            foreach (var point in track.Curves.GetValueOrDefault("expression39", []))
                events.Add((point.Tick, 0, [(byte)(176 + track.Channel), 11, (byte)Math.Round(point.Value * 127)]));
        }
        if (level)
        {
            var points = track.Curves["level"];
            void Volume(int tick, double value) => events.Add((tick, 0, [(byte)(176 + track.Channel), 7, (byte)Math.Clamp((int)Math.Round(value), 0, 127)]));
            Knot? previous = null;
            foreach (var point in points)
            {
                if (previous != null && previous.Value != point.Value)
                    for (var tick = previous.Tick + 20; tick < point.Tick; tick += 20)
                        Volume(tick, previous.Value + (point.Value - previous.Value) * (tick - previous.Tick) / (point.Tick - previous.Tick));
                Volume(point.Tick, point.Value);
                previous = point;
            }
        }
        foreach (var n in track.Notes)
        {
            events.Add((n.Start, 1, [(byte)(144 + n.Channel), (byte)n.Pitch, (byte)n.Velocity]));
            events.Add((n.End, -1, [(byte)(128 + n.Channel), (byte)n.Pitch, (byte)n.Release]));
        }
        using var data = new MemoryStream();
        int last = 0;
        foreach (var e in events.OrderBy(e => e.Tick).ThenBy(e => e.Order))
        {
            Delta(data, e.Tick - last); data.Write(e.Data); last = e.Tick;
        }
        Delta(data, Math.Max(0, track.End - last)); data.Write([255, 47, 0]);
        file.Write("MTrk"u8);
        Span<byte> size = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(size, (int)data.Length);
        file.Write(size); data.WriteTo(file);
    }
    public static void Save(Song song, string path, int? part = null, bool automation = false)
    {
        var tracks = part is int index ? new List<Part> { song.Tracks[0], song.Tracks[index] } : song.Tracks;
        using var file = new MemoryStream();
        file.Write("MThd"u8);
        file.Write([0, 0, 0, 6, 0, 1, (byte)(tracks.Count >> 8), (byte)tracks.Count, (byte)(song.Ppq >> 8), (byte)song.Ppq]);
        var lanes = new HashSet<int>();
        if (automation)
        {
            foreach (var group in tracks.Where(t => t.Notes.Count > 0).GroupBy(t => t.Channel))
            {
                var lane = group.First().Curves.GetValueOrDefault("level", []);
                if (lane.Length == 0 && !group.Any(t => t.Curves.ContainsKey("level"))) continue;
                if (group.Any(t => t.Notes.Any(n => n.Channel != group.Key) || !t.Curves.GetValueOrDefault("level", []).SequenceEqual(lane)) ||
                    tracks.SelectMany(t => t.Events).Any(e => e.TryGetProperty("control", out var cc) && cc.GetInt32() == 7 && e.GetProperty("channel").GetInt32() == group.Key))
                    throw new InvalidOperationException($"Канал {group.Key + 1} содержит разные кривые или уже использует CC7. Выберите обычный экспорт MIDI.");
                if (lane.Length > 0) lanes.Add(group.Key);
            }
        }
        foreach (var t in tracks) WriteTrack(file, t, t.Notes.Count > 0 && lanes.Remove(t.Channel));
        var temp = path + "." + Guid.NewGuid() + ".tmp";
        try { File.WriteAllBytes(temp, file.ToArray()); File.Move(temp, path, true); }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }
}
