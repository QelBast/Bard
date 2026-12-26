using System.Text.Json;

namespace BardStudio;

internal record Preference(string[] Actions, double Amount, string Label);
internal sealed class Taste
{
    internal static readonly JsonSerializerOptions Options = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };
    readonly string file;
    public Feedback Feedback { get; }
    public Dictionary<string, Preference> Entries { get; private set; } = new();
    public string? Error { get; private set; }
    public Taste(string? path = null)
    {
        file = path ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Bard Studio", "copilot-v1.json");
        Feedback = new(file + ".votes");
        try
        {
            if (!File.Exists(file)) return;
            var data = JsonSerializer.Deserialize<Dictionary<string, Preference>>(File.ReadAllText(file), Options);
            if (data == null || data.Keys.Any(string.IsNullOrWhiteSpace) || data.Values.Any(p => p?.Actions is not { Length: > 0 } || p.Amount <= 0 || p.Label == null)) throw new JsonException();
            Entries = data;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            Error = "Не удалось прочитать память. Сбросьте её для новой записи.";
        }
    }
    public void Reset()
    {
        if (File.Exists(file)) File.Delete(file);
        Feedback.Reset();
        Entries.Clear(); Error = null;
    }
    public void Remember(Suggestions response, int choice)
    {
        if (Error != null) throw new InvalidOperationException(Error);
        var copy = new Dictionary<string, Preference>(Entries);
        foreach (var plan in response.Parts)
        {
            var take = plan.Variants[choice - 1];
            var label = plan.Summary.Split(" · ").Where(x => x != "по памяти" && !x.EndsWith('%'));
            LearningWindow.Put(copy, plan.Key, new Preference(plan.Actions, take.Strength / .61, string.Join(" · ", label) + $"  ({take.Strength:0%})"));
        }
        copy = LearningWindow.Recent(copy, file);
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        var temp = file + Guid.NewGuid() + ".tmp";
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(copy, Options));
            File.Move(temp, file, true);
            Entries = copy;
        }
        finally { File.Delete(temp); }
    }
}
