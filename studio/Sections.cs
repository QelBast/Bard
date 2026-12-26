using System.Text.Json;
using System.Text.Json.Nodes;

namespace BardStudio;

public partial class StudioSession
{
    // Destination is a boundary index in the original order, including the end.
    public bool MoveSection(int from, int destination)
    {
        var edges = Song.Markers().Select(m => m.Tick).Append(Song.End).ToArray();
        int count = edges.Length - 1;
        if (edges[0] != 0 || edges.Any(t => t % Song.Bar != 0) ||
            edges.Zip(edges.Skip(1)).Any(x => x.First >= x.Second))
            throw new InvalidOperationException("Проверьте границы секций. Они должны начинаться на первой доле такта.");
        if (from < 0 || from >= count || destination < 0 || destination > count) throw new ArgumentOutOfRangeException();
        if (destination == from || destination == from + 1) return false;
        var order = Enumerable.Range(0, count).ToList();
        order.RemoveAt(from);
        order.Insert(destination > from ? destination - 1 : destination, from);
        var offsets = new int[count];
        int cursor = 0;
        foreach (var i in order)
        {
            offsets[i] = cursor - edges[i];
            cursor += edges[i + 1] - edges[i];
        }
        int Section(int tick)
        {
            int i = Array.BinarySearch(edges, tick);
            return Math.Clamp(i < 0 ? ~i - 1 : i, 0, count - 1);
        }
        JsonElement MoveEvent(JsonElement ev)
        {
            var time = ev.GetProperty("time").GetInt32();
            var type = ev.GetProperty("type").GetString();
            if (time >= Song.End || type is "set_tempo" or "time_signature" or "track_name" || (time == 0 && type != "marker")) return ev;
            var obj = JsonNode.Parse(ev.GetRawText())!;
            obj["time"] = time + offsets[Section(time)];
            return JsonSerializer.SerializeToElement(obj);
        }
        IEnumerable<Tone> MoveNotes(Tone n)
        {
            // Split sustained notes only at a seam whose neighbours change.
            int start = n.Start, delta = offsets[Section(n.Start)];
            for (int i = Section(n.Start) + 1; i < count && edges[i] < n.End; i++)
            {
                if (offsets[i] == delta) continue;
                yield return n with { Start = start + delta, End = edges[i] + delta };
                start = edges[i]; delta = offsets[i];
            }
            yield return n with { Start = start + delta, End = n.End + delta };
        }
        var tracks = Song.Tracks.Select(t => t with
        {
            Cuts = t.Cuts == null ? null : Boundaries(t).Where(i => i < Length).Select(i => i + offsets[Section(i * Song.Bar)] / Song.Bar)
                 .Concat(order.Select(i => (edges[i] + offsets[i]) / Song.Bar)).Append(Length).Distinct().Order().ToArray(),
            Curves = t.Curves.ToDictionary(x => x.Key, x => x.Value.Select(k => k.Tick == Song.End ? k : k with { Tick = k.Tick + offsets[Section(k.Tick)] }).OrderBy(k => k.Tick).ToArray()),
            Notes = t.Notes.SelectMany(MoveNotes).OrderBy(n => n.Start).ThenBy(n => n.Pitch).ToList(),
            Events = t.Events.Select(MoveEvent).OrderBy(e => e.GetProperty("time").GetInt32()).ToList()
        }).ToList();
        var edit = new Edit(Index, [], [], revision, ++serial, Song.Tracks, tracks, edges[from], edges[from] + offsets[from]);
        Apply(edit, true); past.Push(edit); future.Clear(); return true;
    }
}
