using System.Text.Json;

namespace BardStudio;

internal record Take(string Name, Tone[] Notes, double Strength);
internal record PartPlan(int Index, string Key, string[] Actions, bool Counter, bool Neural, string Summary, Take[] Variants);
internal record Suggestions(PartPlan[] Parts)
{
    public bool Neural => Parts.Any(p => p.Neural);
    public bool Counter => Parts.Any(p => p.Counter);
    public Take[] Variants => Parts[0].Variants;
}

internal sealed class Proposal
{
    readonly Song original;
    readonly int revision;
    readonly StudioSession owner;
    public int Track { get; }
    public int First { get; }
    public int End { get; }
    public Suggestions Response { get; }
    public List<Song> Choices { get; } = [];
    public int[] Targets { get; }
    public List<Tone[]> Notes { get; } = [];

    public static async Task<Proposal> Generate(StudioSession source, int track, int first, int end, string prompt, CancellationToken token, Taste? taste = null, string? genre = null, bool ensemble = false)
    {
        if (!File.Exists(Backend.Python)) throw new InvalidOperationException("Для Copilot нужна полная версия Bard Studio.");
        var prefix = Path.Combine(Path.GetTempPath(), "bard-" + Guid.NewGuid());
        var original = source.Song;
        int revision = source.Revision;
        try
        {
            original.Save(prefix + ".bard");
            File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(new { index = track, start = first, end, prompt, genre, ensemble, library = Path.Combine(MainWindow.UserHome, "models-v1"), seed = Random.Shared.Next(), preferences = taste?.Entries }, Taste.Options));
            await Backend.Run(["-m", "bard.copilot", prefix + ".bard", prefix + ".json", prefix + ".out"], token);
            token.ThrowIfCancellationRequested();
            if (original != source.Song || revision != source.Revision) throw new InvalidOperationException("Проект изменился. Повторите запрос.");
            var response = JsonSerializer.Deserialize<Suggestions>(File.ReadAllText(prefix + ".out"), new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower })!;
            return new(source, track, first, end, taste?.Feedback.Rank(response) ?? response);
        }
        finally
        {
            foreach (var ext in new[] { ".bard", ".json", ".out" }) File.Delete(prefix + ext);
        }
    }
    internal Proposal(StudioSession source, int index, int first, int end, Suggestions response)
    {
        owner = source; original = source.Song; revision = source.Revision;
        First = first; End = end; Response = response;
        var plans = response.Parts;
        if (first < 0 || end > original.End || first >= end || plans.Length == 0 || response.Variants.Length is < 2 or > 3 ||
         plans.Any(p => p.Index < 1 || p.Index >= original.Tracks.Count || p.Variants.Length != response.Variants.Length))
            throw new InvalidDataException("Не удалось проверить варианты.");
        Track = plans.Any(p => p.Index == index || p.Actions.Contains("ensemble")) ? index : plans[0].Index;
        Targets = plans.Select(p => p.Counter ? original.Tracks.Count : p.Index).ToArray();
        if (Targets.Distinct().Count() != Targets.Length) throw new InvalidDataException("Повторная правка партии.");
        bool Within(Tone n) => n.Start >= first && n.End <= end;
        var used = original.Tracks.Skip(1).SelectMany(t => t.Notes.Select(n => n.Channel).Append(t.Channel)).ToHashSet();
        var channel = Enumerable.Range(0, 16).FirstOrDefault(c => c != 9 && !used.Contains(c), -1);
        if (response.Counter && channel < 0) throw new InvalidOperationException("Нет свободного канала MIDI для новой партии.");
        for (int i = 0; i <= response.Variants.Length; i++)
        {
            var tracks = original.Tracks.ToList();
            var preview = new List<Tone>();
            foreach (var plan in plans)
            {
                var part = original.Tracks[plan.Index];
                var notes = i == 0 ? part.Notes.Where(Within).ToArray() : plan.Variants[i - 1].Notes;
                bool fill = plan.Actions.Contains("fill");
                if (notes.Length == 0 && !(i == 0 && (fill || plan.Actions.Contains("session"))) || notes.Any(n => !Within(n) || n.Start >= n.End || n.Pitch is < 0 or > 127 || n.Channel is < 0 or > 15 || n.Velocity is < 1 or > 127))
                    throw new InvalidDataException("Ноты выходят за пределы фрагмента.");
                if (fill && i != 0)
                {
                    var occupied = part.Notes.SelectMany(n => Enumerable.Range(n.Start / 1920, (n.End - 1) / 1920 - n.Start / 1920 + 1)).ToHashSet();
                    if (notes.Any(n => n.Start / 1920 != (n.End - 1) / 1920 || occupied.Contains(n.Start / 1920)))
                        throw new InvalidDataException("Правка задевает занятый такт.");
                    notes = notes.Concat(part.Notes.Where(Within)).ToArray();
                }
                preview.AddRange(notes);
                if (plan.Counter)
                {
                    var name = "Контрмелодия " + (tracks.Count(t => t.Role == "counter") + 1);
                    tracks.Add(new(name, i == 0 ? [] : notes.Select(n => n with { Channel = channel }).ToList(),
                        [JsonSerializer.SerializeToElement(new { type = "program_change", time = 0, channel, program = 81 })], original.End, "counter"));
                }
                else if (i != 0)
                {
                    tracks[plan.Index] = part with { Notes = part.Notes.Where(n => !Within(n)).Concat(notes).OrderBy(n => n.Start).ThenBy(n => n.Pitch).ToList() };
                }
            }
            Notes.Add(preview.ToArray());
            Choices.Add(original with { Tracks = tracks });
        }
    }

    public StudioSession Audition(int choice, bool solo)
    {
        var temp = new StudioSession();
        temp.Open(Choices[choice]);
        for (int i = 1; i < original.Tracks.Count; i++)
        {
            var stack = temp.Rack(i);
            stack.Clear(); stack.AddRange(owner.Rack(i));
        }
        temp.Choose(Track, First);
        var audible = choice == 0 ? Response.Parts.Select(p => p.Index) : Targets;
        if (Response.Parts[0].Actions.Contains("ensemble")) audible = audible.Append(Track);
        temp.Mute = solo ? Enumerable.Range(1, temp.Song.Tracks.Count - 1).Except(audible).ToHashSet() : new(owner.Mute);
        if (!solo) temp.Mute.ExceptWith(Targets.Concat(Response.Parts.Select(p => p.Index)).Append(Track));
        return temp;
    }

    public void Accept(int choice)
    {
        if (choice < 1 || choice >= Choices.Count) throw new InvalidOperationException("Выберите вариант для применения.");
        if (original != owner.Song || revision != owner.Revision) throw new InvalidOperationException("Проект изменился. Создайте варианты заново.");
        owner.ApplyProposal(Choices[choice], Track, First);
    }
}

public partial class StudioSession
{
    internal void ApplyProposal(Song proposal, int track, int tick)
    {
        var edit = new Edit(track, [], [], revision, ++serial, Song.Tracks, proposal.Tracks, Cursor, tick);
        Apply(edit, true); past.Push(edit); future.Clear();
    }
}
