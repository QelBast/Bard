using System.Text.Json;
using System.Security.Cryptography;

namespace BardStudio;

internal record ListenerVote(double[] Vector, int Stars);

internal sealed class ListenerRatings(string path)
{
    public string FileName => path;
    public static string Id(string project) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(project)));
    public Dictionary<string, ListenerVote> Read()
    {
        if (!File.Exists(path)) return new();
        var votes = JsonSerializer.Deserialize<Dictionary<string, ListenerVote>>(File.ReadAllText(path), Taste.Options);
        if (votes == null || votes.Values.Any(v => v == null || v.Stars is < 1 or > 5 ||
            v.Vector is not { Length: 24 } || v.Vector.Any(x => Math.Abs(x) > 1)))
            throw new InvalidDataException("Не удалось прочитать оценки слушателя.");
        return votes;
    }

    public void Set(string id, double[] vector, int stars)
    {
        if (stars is < 1 or > 5) throw new ArgumentOutOfRangeException(nameof(stars));
        var votes = Read();
        var old = votes.GetValueOrDefault(id);
        if (old?.Stars == stars) votes.Remove(id); else LearningWindow.Put(votes, id, new ListenerVote(vector, stars));
        votes = LearningWindow.Recent(votes, path);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var tmp = path + Guid.NewGuid().ToString("N");
        try
        {
            File.WriteAllText(tmp, JsonSerializer.Serialize(votes, Taste.Options));
            File.Move(tmp, path, true);
        }
        finally { File.Delete(tmp); }
    }
}
