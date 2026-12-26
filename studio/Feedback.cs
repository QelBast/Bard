using System.Text.Json;

namespace BardStudio;

internal record Votes(int Yes = 0, int No = 0)
{
    public double Estimate => (1.0 + Yes) / (2.0 + Yes + No);
}
internal record Ranking(bool Enabled, Dictionary<string, Votes> Counts);

internal sealed class Feedback
{
    readonly string file;
    Ranking model = new(true, new());
    public bool Enabled => model.Enabled;
    public int Positive => model.Counts.Values.Sum(v => v.Yes);
    public int Negative => model.Counts.Values.Sum(v => v.No);
    public bool Damaged { get; private set; }
    public Feedback(string path)
    {
        file = path;
        if (!File.Exists(file)) return;
        try
        {
            var saved = JsonSerializer.Deserialize<Ranking>(File.ReadAllText(file));
            if (saved?.Counts == null || saved.Counts.Values.Any(v => v == null || v.Yes < 0 || v.No < 0)) throw new JsonException();
            model = saved;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            Damaged = true; model = new(false, new());
        }
    }
    void Save(Ranking next)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        string temp = file + Guid.NewGuid() + ".tmp";
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(next));
            File.Move(temp, file, true);
            model = next;
        }
        finally { File.Delete(temp); }
    }
    public void Enable(bool enabled) => Save(model with { Enabled = enabled });
    public void Reset()
    {
        if (File.Exists(file)) File.Delete(file);
        model = new(Damaged || model.Enabled, new()); Damaged = false;
    }
    static string Key(PartPlan p, int i) => p.Key + "/" + string.Join("+", p.Actions) + "/" + p.Variants[i].Name;
    public void Vote(Suggestions response, int choice, bool positive)
    {
        if (!Enabled || choice < 1) return;
        var copy = new Dictionary<string, Votes>(model.Counts);
        foreach (var key in response.Parts.Select(p => Key(p, choice - 1)).Distinct())
        {
            var v = copy.GetValueOrDefault(key) ?? new Votes();
            LearningWindow.Put(copy, key, positive ? v with { Yes = v.Yes + 1 } : v with { No = v.No + 1 });
        }
        Save(new(true, LearningWindow.Recent(copy, file)));
    }
    public Suggestions Rank(Suggestions response)
    {
        if (!Enabled || model.Counts.Count == 0) return response;
        double Score(int i) => response.Parts.Average(p => model.Counts.GetValueOrDefault(Key(p, i))?.Estimate ?? .5);
        var order = Enumerable.Range(0, response.Variants.Length).OrderByDescending(Score).ToArray();
        return new(response.Parts.Select(p => p with { Variants = order.Select(i => p.Variants[i]).ToArray() }).ToArray());
    }
}
