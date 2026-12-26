namespace BardStudio;

internal static class LearningWindow
{
    public const int Limit = 1024;

    // Preserve the previous unbounded library once before migrating it.
    public static Dictionary<string, T> Recent<T>(Dictionary<string, T> entries, string file)
    {
        if (entries.Count <= Limit) return entries;
        var backup = file + ".pre25";
        if (File.Exists(file) && !File.Exists(backup)) File.Copy(file, backup);
        return entries.TakeLast(Limit).ToDictionary(e => e.Key, e => e.Value);
    }
    public static void Put<T>(Dictionary<string, T> entries, string key, T value)
    {
        // Dictionary reuses removed slots. Rebuild on replacement to keep recency order.
        if (entries.ContainsKey(key))
        {
            var kept = entries.Where(e => e.Key != key).ToArray();
            entries.Clear();
            foreach (var item in kept) entries.Add(item.Key, item.Value);
        }
        entries[key] = value;
    }
}
