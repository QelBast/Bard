using System.Diagnostics;
using System.Runtime.InteropServices;

namespace BardStudio;

public sealed class MidiPlayer
{
    [DllImport("winmm")] static extern int midiOutOpen(out nint handle, uint id, nint proc, nint data, uint flags);
    [DllImport("winmm")] static extern int midiOutShortMsg(nint handle, int message);
    [DllImport("winmm")] static extern int midiOutReset(nint handle);
    [DllImport("winmm")] static extern int midiOutClose(nint handle);
    nint handle;
    readonly Stopwatch watch = new();
    readonly List<(int Tick, int Message)> events = new();
    int start, index;
    public bool Playing => watch.IsRunning;
    public void Start(StudioSession s)
    {
        Stop();
        if (!OperatingSystem.IsWindows() || midiOutOpen(out handle, uint.MaxValue, 0, 0, 0) != 0)
            throw new InvalidOperationException("Нет доступного устройства MIDI для прослушивания.");
        start = s.Cursor; index = 0; events.Clear();
        for (int i = 1; i < s.Song.Tracks.Count; i++)
        {
            if (!s.Audible(i)) continue;
            var t = s.Song.Tracks[i];
            midiOutShortMsg(handle, 0xc0 | t.Channel | (t.Program << 8));
            foreach (var n in t.Notes.Where(n => n.End > start))
            {
                events.Add((Math.Max(n.Start, start), 0x90 | n.Channel | (n.Pitch << 8) | (n.Velocity << 16)));
                events.Add((n.End, 0x80 | n.Channel | (n.Pitch << 8)));
            }
        }
        events.Sort((a, b) => a.Tick == b.Tick ? a.Message.CompareTo(b.Message) : a.Tick.CompareTo(b.Tick));
        watch.Restart(); Tick(s);
    }
    public void Tick(StudioSession s)
    {
        if (!Playing) return;
        s.Cursor = start + (int)(watch.Elapsed.TotalMilliseconds * 1000 * s.Song.Ppq / s.Song.Tempo);
        while (index < events.Count && events[index].Tick <= s.Cursor) midiOutShortMsg(handle, events[index++].Message);
        if (s.Cursor >= s.Song.End) { Stop(); s.Cursor = 0; }
    }
    public void Stop()
    {
        watch.Reset();
        if (handle != 0) { midiOutReset(handle); midiOutClose(handle); handle = 0; }
    }
}


