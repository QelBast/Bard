using System.Text.Json;
using System.Security.Cryptography;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using static BardStudio.Palette;

namespace BardStudio;

internal record Snapshot(Guid Id, Guid? Parent, DateTimeOffset Time, string Project, string Change, string Digest, int Bars, int Bpm);
internal sealed class VersionStore(string folder)
{
    internal Snapshot? Current;
    internal string FileFor(Guid id) => Path.Combine(folder, id.ToString("N") + ".bard");
    public List<Snapshot> List()
    {
        List<Snapshot> all = [];
        if (!Directory.Exists(folder)) return all;
        foreach (var f in Directory.EnumerateFiles(folder, "*.json"))
        {
            try
            {
                var v = JsonSerializer.Deserialize<Snapshot>(File.ReadAllText(f));
                if (v != null && Path.GetFileNameWithoutExtension(f) == v.Id.ToString("N") && File.Exists(FileFor(v.Id))) all.Add(v);
            }
            catch (JsonException) { }
        }
        return all.OrderByDescending(v => v.Time).ToList();
    }
    internal Snapshot Save(Song song, string label, string action, bool force = false)
    {
        Directory.CreateDirectory(folder);
        var id = Guid.NewGuid();
        string path = FileFor(id);
        song.Save(path);
        try
        {
            using var stream = File.OpenRead(path);
            var hash = Convert.ToHexString(SHA256.HashData(stream));
            stream.Close();
            if (!force && Current?.Digest == hash && File.Exists(FileFor(Current.Id)))
            {
                File.Delete(path); return Current;
            }
            var entry = new Snapshot(id, Current?.Id, DateTimeOffset.Now, label, action, hash, song.End / song.Bar, song.Bpm);
            var meta = Path.ChangeExtension(path, "json");
            File.WriteAllText(meta + ".tmp", JsonSerializer.Serialize(entry));
            File.Move(meta + ".tmp", meta);
            return Current = entry;
        }
        catch { File.Delete(path); throw; }
    }
}

public partial class MainWindow
{
    internal readonly VersionStore versions = new(Path.Combine(UserHome, "versions"));
    internal static readonly string UserHome = Environment.GetCommandLineArgs().Contains("--check") ?
        Path.Combine(Backend.Root, "runs", "studio-check", Guid.NewGuid().ToString("N")) :
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Bard Studio");
    internal void SnapshotNow(string action, bool force = false)
    {
        versions.Save(session.Song, name, action, force);
    }
    void RememberResult(string action)
    {
        try { SnapshotNow(action); }
        catch (Exception e) { Message("Результат открыт. Не удалось записать историю. " + e.Message); }
    }
    internal void Restore(Snapshot v)
    {
        var file = versions.FileFor(v.Id);
        using (var stream = File.OpenRead(file))
        {
            if (Convert.ToHexString(SHA256.HashData(stream)) != v.Digest) throw new InvalidDataException("Файл версии изменён.");
        }
        Load(file, v.Project);
        versions.Current = v;
        Message("Открыта версия " + v.Id.ToString("N")[..6] + ". Следующая генерация создаст ветку.");
    }
    internal async Task VersionDialog()
    {
        if (job != null) return;
        Stop();
        var dlg = new Window { Title = "История генераций", Width = 865, Height = 565, MinWidth = 730, MinHeight = 410, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var rows = new StackPanel { Spacing = 6 };
        var info = Txt("Откройте раннюю версию и создайте от неё новую ветку.", 13, Muted);
        string Short(Guid? id) => id?.ToString("N")[..6] ?? "начало";
        int page = 0; int last = 0;
        void Draw()
        {
            rows.Children.Clear();
            try
            {
                var all = versions.List();
                if (all.Count == 0) rows.Children.Add(Txt("Пока нет версий. Сохраните снимок или создайте трек.", 14, Muted));
                last = Math.Max(0, (all.Count - 1) / 40); page = Math.Min(page, last);
                info.Text = $"Стр. {page + 1}/{last + 1}   ·   Версий {all.Count}   ·   Файлы проектов {all.Sum(v => new FileInfo(versions.FileFor(v.Id)).Length) / 1048576d:0.0} МБ";
                foreach (var v in all.Take((page + 1) * 40).Skip(page * 40))
                {
                    var active = versions.Current?.Id == v.Id;
                    var node = Btn("", () =>
                    {
                        try
                        {
                            SnapshotNow("Перед возвратом");
                            Restore(v); dlg.Close();
                        }
                        catch (Exception ex) { info.Text = ex.Message; }
                    });
                    node.HorizontalAlignment = HorizontalAlignment.Stretch;
                    node.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                    node.Content = Line("128,*,150,150", Txt(v.Time.ToLocalTime().ToString("dd.MM.yy   HH:mm"), 13, Muted),
                        Stack("24,22", Txt(v.Change, 14, active ? Mint : Text, true), Txt(v.Project, 12, Muted)),
                        Txt($"{v.Bars} т.   ·   {v.Bpm} BPM", 13, Muted), Txt($"{Short(v.Parent)} → {Short(v.Id)}", 13, active ? Mint : Accent));
                    rows.Children.Add(node);
                }
            }
            catch (Exception e) { info.Text = e.Message; }
        }
        Draw();
        dlg.Content = PanelBox(Stack("52,34,*,50", Line("*,Auto", Txt("История генераций", 22, Text, true),
            Btn("Сохранить снимок", () => { try { SnapshotNow("Снимок вручную", true); Draw(); } catch (Exception e) { info.Text = e.Message; } }, "primary")),
            Txt("Справа указаны родитель и версия. Перед возвратом сохраняется текущее состояние.", 13, Muted),
            new ScrollViewer { Content = rows }, Line("*,Auto,Auto,Auto", info, Btn("Назад", () => { if (page > 0) { page--; Draw(); } }), Btn("Далее", () => { if (page < last) { page++; Draw(); } }), Btn("Закрыть", dlg.Close))), new(21), Bg);
        await dlg.ShowDialog(this);
    }
}
