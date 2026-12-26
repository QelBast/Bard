using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;
namespace BardStudio;

internal record StorageEntry(string File, string Type, long Bytes, string Hash, DateTime Date, string Label);
internal record StorageScan(List<StorageEntry> Projects, List<StorageEntry> Duplicates, int Skipped)
{
    internal static string Digest(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream));
    }
    internal static StorageScan Find(IEnumerable<string> roots, CancellationToken token)
    {
        var options = new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true, AttributesToSkip = FileAttributes.ReparsePoint };
        List<StorageEntry> entries = [];
        int skipped = 0;
        var paths = roots.Where(Directory.Exists).SelectMany(r => Directory.EnumerateFiles(r, "*", options)).Distinct(StringComparer.OrdinalIgnoreCase);
        foreach (var path in paths)
        {
            token.ThrowIfCancellationRequested();
            string ext = Path.GetExtension(path).ToLowerInvariant();
            if (ext is not (".bard" or ".wav" or ".mid" or ".midi" or ".flac" or ".aif" or ".aiff")) continue;
            try
            {
                var info = new FileInfo(path);
                var label = Path.Combine(info.Directory!.Name, info.Name);
                var type = ext == ".bard" ? "Проект" : ext is ".mid" or ".midi" ? "MIDI" : "Аудио";
                entries.Add(new(path, type, info.Length, Digest(path), info.LastWriteTime, label));
                if (ext != ".bard") continue;
                if (info.Length > 256L * 1024 * 1024) { skipped++; continue; }
                using var file = File.OpenRead(path);
                using var json = JsonDocument.Parse(file);
                if (json.RootElement.ValueKind == JsonValueKind.Object && json.RootElement.TryGetProperty("studio_mix", out var mix) && mix.ValueKind == JsonValueKind.Object)
                    foreach (var kv in mix.EnumerateObject())
                    {
                        if (kv.Value.TryGetProperty("sample", out var sample) && sample.ValueKind == JsonValueKind.Object)
                        {
                            var pcm = sample.GetProperty("pcm").GetBytesFromBase64();
                            var channels = sample.GetProperty("channels").GetInt32();
                            entries.Add(new(path, "Семпл", pcm.Length, channels + "-" + Convert.ToHexString(SHA256.HashData(pcm)), info.LastWriteTime, $"{label} · дорожка {kv.Name}"));
                        }
                    }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or InvalidOperationException or FormatException or KeyNotFoundException) { skipped++; }
        }
        var duplicates = entries.GroupBy(e => (e.Type, e.Hash)).Where(g => g.Count() > 1).OrderByDescending(g => g.First().Bytes).SelectMany(g => g).ToList();
        return new(entries.Where(e => e.Type == "Проект").OrderBy(e => e.Date).ToList(), duplicates, skipped);
    }
}

internal static class ProjectArchive
{
    const long Limit = 256L * 1024 * 1024;
    public static string Pack(string source, string folder)
    {
        if (new FileInfo(source).Length > Limit) throw new InvalidDataException("Проект превышает 256 МиБ.");
        Song.Load(source);
        Directory.CreateDirectory(folder);
        var key = StorageScan.Digest(source);
        var output = Path.Combine(folder, Path.GetFileNameWithoutExtension(source) + "-" + key[..12] + ".bardzip");
        var temp = output + "." + Guid.NewGuid() + ".tmp";
        try
        {
            using (var z = ZipFile.Open(temp, ZipArchiveMode.Create))
            {
                z.CreateEntryFromFile(source, "project.bard", CompressionLevel.Optimal);
                using var writer = new StreamWriter(z.CreateEntry("sha256").Open());
                writer.Write(key);
            }
            using (var z = ZipFile.OpenRead(temp))
            {
                using var input = z.GetEntry("project.bard")!.Open();
                if (Convert.ToHexString(SHA256.HashData(input)) != key) throw new IOException("Ошибка проверки копии.");
            }
            File.Move(temp, output);
            return output;
        }
        finally { File.Delete(temp); }
    }
    public static string Restore(string archive, string folder)
    {
        Directory.CreateDirectory(folder);
        using var z = ZipFile.OpenRead(archive);
        if (z.Entries.Count != 2 || z.GetEntry("project.bard") is not { } data || data.Length > Limit || z.GetEntry("sha256") is not { Length: 64 } hash)
            throw new InvalidDataException("Нужен архив проекта Bard.");
        using var reader = new StreamReader(hash.Open());
        string digest = reader.ReadToEnd();
        var target = Path.Combine(folder, Path.GetFileNameWithoutExtension(archive) + "-" + Guid.NewGuid().ToString("N")[..8] + ".bard");
        string tmp = target + ".tmp";
        try
        {
            using (var input = data.Open())
            using (var output = new FileStream(tmp, FileMode.CreateNew))
            {
                var buffer = new byte[81920];
                int n;
                while ((n = input.Read(buffer)) > 0)
                {
                    if (output.Position + n > data.Length) throw new InvalidDataException("Неверная длина проекта.");
                    output.Write(buffer, 0, n);
                }
            }
            if (StorageScan.Digest(tmp) != digest) throw new InvalidDataException("Контрольная сумма не совпала.");
            Song.Load(tmp);
            File.Move(tmp, target);
            return target;
        }
        finally { File.Delete(tmp); }
    }
}

public partial class MainWindow
{
    internal async Task StorageDialog(string? testRoot = null)
    {
        if (job != null) return;
        Stop();
        var dlg = Popup("Проекты и дубликаты", 630);
        var rows = new StackPanel { Spacing = 6 };
        var status = Txt("Нажмите «Проверить», чтобы найти проекты и совпадения.", 13, Muted);
        var folder = Txt("Генерации и история версий", 13, Mint, true);
        var modes = List(["Проекты", "Дубликаты", "Архивы"], 0);
        var root = Path.Combine(UserHome, "archives");
        string[] roots = [Path.Combine(Backend.Root, "runs", "studio"), Path.Combine(UserHome, "versions")];
        if (testRoot != null) { roots = [testRoot]; folder.Text = "Тестовые проекты"; }
        StorageScan scan = new([], [], 0);
        var check = Btn("Проверить", () => { }, "primary");
        using var cancel = new CancellationTokenSource();
        int page = 0;
        var pages = Txt("", 13, Muted);
        bool busy = false;
        async Task Run(Func<Task<string>> work)
        {
            if (busy) return;
            busy = true;
            rows.IsEnabled = modes.IsEnabled = check.IsEnabled = false;
            try { status.Text = "Обрабатываю файлы…"; status.Text = await work(); Detail(status, status.Text); Draw(); }
            catch (Exception e) { status.Text = e.Message; }
            finally { busy = false; rows.IsEnabled = modes.IsEnabled = check.IsEnabled = true; }
        }
        void Detail(Control c, string text) { ToolTip.SetTip(c, text); }
        void Draw()
        {
            rows.Children.Clear();
            var files = modes.SelectedIndex switch
            {
                0 => scan.Projects,
                1 => scan.Duplicates,
                _ => Directory.Exists(root) ? new DirectoryInfo(root).GetFiles("*.bardzip").OrderByDescending(f => f.LastWriteTime).Select(f => new StorageEntry(f.FullName, "Архив", f.Length, "", f.LastWriteTime, f.Name)).ToList() : new List<StorageEntry>()
            };
            int last = Math.Max(0, (files.Count - 1) / 25); page = Math.Clamp(page, 0, last);
            pages.Text = $"{page + 1} / {last + 1}   ·   Записей {files.Count}";
            foreach (var entry in files.Skip(page * 25).Take(25))
            {
                var label = Stack("24,20", Txt(entry.Label, 14, Text, true), Txt(entry.File, 11, Muted));
                Detail(label, entry.File);
                Control action;
                if (modes.SelectedIndex == 1) action = Txt(entry.Hash[..10], 12, Mint);
                else if (modes.SelectedIndex == 0) action = Btn("В архив", () => _ = Run(async () =>
                {
                    await Task.Run(() => ProjectArchive.Pack(entry.File, root));
                    return "Копия проверена и сохранена в «Архивах».";
                }));
                else action = Btn("Восстановить", async () =>
                {
                    if (busy) return;
                    var to = (await dlg.StorageProvider.OpenFolderPickerAsync(new() { Title = "Куда восстановить копию?" })).FirstOrDefault()?.TryGetLocalPath();
                    if (to != null) await Run(async () => "Создан файл " + await Task.Run(() => ProjectArchive.Restore(entry.File, to)));
                });
                rows.Children.Add(Line("*,94,88,128", label, Stack("24,20", Txt(entry.Type, 13, Mint), Txt(entry.Date.ToString("dd.MM.yy"), 12, Muted)), Txt($"{entry.Bytes / 1048576d:0.##} МБ", 12, Muted), action));
            }
            if (files.Count == 0) rows.Children.Add(Txt("Пока нет записей.", 14, Muted));
        }
        async Task Scan()
        {
            await Run(async () =>
            {
                scan = await Task.Run(() => StorageScan.Find(roots, cancel.Token)); page = 0;
                return $"Проектов {scan.Projects.Count}   ·   Записей с совпадениями {scan.Duplicates.Count}   ·   Пропущено {scan.Skipped}";
            });
        }
        check.Click += async (_, _) => await Scan();
        modes.SelectionChanged += (_, _) => { page = 0; Draw(); };
        async void PickRoot()
        {
            if (busy) return;
            var path = (await dlg.StorageProvider.OpenFolderPickerAsync(new() { Title = "Папка с проектами или семплами" })).FirstOrDefault()?.TryGetLocalPath();
            if (path != null) { roots = [path]; folder.Text = path; if (modes.SelectedIndex == 2) modes.SelectedIndex = 0; await Scan(); }
        }
        async void External()
        {
            if (busy) return;
            var file = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Открыть архив", AllowMultiple = false, FileTypeFilter = [new("Bard") { Patterns = ["*.bardzip"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (file == null) return;
            var to = (await dlg.StorageProvider.OpenFolderPickerAsync(new() { Title = "Куда восстановить копию?" })).FirstOrDefault()?.TryGetLocalPath();
            if (to != null) await Run(async () => "Создан файл " + await Task.Run(() => ProjectArchive.Restore(file, to)));
        }
        dlg.Closing += (_, _) => cancel.Cancel();
        dlg.Content = PanelBox(Stack("50,40,36,*,34,35,48",
            Line("*,170", Txt("Проекты и дубликаты", 22, Text, true), modes),
            Line("*,132,132", folder, Btn("Папка…", PickRoot), check),
            Txt("Сначала старые проекты. Одинаковые коды указывают на совпадения. Исходники сохраняются.", 13, Muted),
            new ScrollViewer { Content = rows }, status, Txt("Архивы сохраняются в %LOCALAPPDATA%\\Bard Studio\\archives. В архив входит файл .bard.", 12, Muted),
            Line("Auto,Auto,*,Auto,Auto", Btn("Назад", () => { page--; Draw(); }), Btn("Далее", () => { page++; Draw(); }), pages, Btn("Открыть .bardzip", External), Btn("Закрыть", dlg.Close))), new(22), Bg);
        Draw();
        if (testRoot != null) await Scan();
        await dlg.ShowDialog(this);
    }
}
