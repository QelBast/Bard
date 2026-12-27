using System.Runtime.InteropServices;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Win32;

internal sealed class Installation
{
    internal const string Version = "5.6";
    internal const string Marker = ".bard-installed.json";
    internal readonly string Home, Menu, Key;
    internal Installation(string test = null)
    {
        Home = test ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Bard Studio");
        Menu = test == null ? Environment.GetFolderPath(Environment.SpecialFolder.Programs) : Directory.CreateDirectory(Path.Combine(test, "Menu")).FullName;
        Key = test == null ? @"Software\Microsoft\Windows\CurrentVersion\Uninstall\BardStudio" : @"Software\BardStudioSetupTest\" + Guid.NewGuid().ToString("N");
    }
    internal string Link => Path.Combine(Menu, "Bard Studio.lnk");
    internal string Root { get { using var key = Registry.CurrentUser.OpenSubKey(Key); return key?.GetValue("InstallLocation") as string; } }
    internal string InstalledVersion { get { using var key = Registry.CurrentUser.OpenSubKey(Key); return key?.GetValue("DisplayVersion") as string; } }
    internal IEnumerable<string> Legacy => Enumerable.Range(0, 6).Select(i => Path.Combine(Home, "5." + i)).Where(p => File.Exists(Path.Combine(p, "BardStudio.exe")) && File.Exists(Path.Combine(p, "bard", "modern.py")));
    static void Normal(string path)
    {
        if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0) throw new IOException("Обнаружена ссылка. Проверьте каталог " + path);
    }
    static IEnumerable<string> Files(string folder)
    {
        Normal(folder);
        foreach (var file in Directory.EnumerateFiles(folder)) { Normal(file); yield return file; }
        foreach (var dir in Directory.EnumerateDirectories(folder)) foreach (var file in Files(dir)) yield return file;
    }
    static string Hash(string file)
    {
        using var f = File.OpenRead(file);
        return Convert.ToHexString(SHA256.HashData(f));
    }
    internal static void Seal(string path)
    {
        var manifest = Files(path).ToDictionary(f => Path.GetRelativePath(path, f), Hash);
        if (!manifest.ContainsKey("BardStudio.exe") || !manifest.ContainsKey("BardMaintenance.exe")) throw new IOException("Неполный комплект программы.");
        File.WriteAllText(Path.Combine(path, Marker), JsonSerializer.Serialize(manifest));
    }
    static Dictionary<string, string> Manifest(string root)
    {
        if (!Path.IsPathFullyQualified(root) || Directory.GetParent(root) == null) throw new IOException("Проверьте каталог Bard.");
        Normal(root);
        var path = Path.Combine(root, Marker);
        Normal(path);
        var map = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path));
        if (map == null || !map.ContainsKey("BardStudio.exe") || !map.ContainsKey("BardMaintenance.exe")) throw new IOException("Повреждён список файлов Bard.");
        return map;
    }
    static void EmptyDirectories(string root)
    {
        Normal(root);
        foreach (var p in Directory.GetDirectories(root)) EmptyDirectories(p);
        if (!Directory.EnumerateFileSystemEntries(root).Any()) Directory.Delete(root);
    }
    // Never derive a deletion path from JSON. Keep unknown or modified files in the renamed folder.
    static void Retire(string root, Dictionary<string, string> manifest, bool legacy = false)
    {
        foreach (var f in Files(root))
        {
            var rel = Path.GetRelativePath(root, f);
            if (rel.StartsWith(@"runs\studio\", StringComparison.OrdinalIgnoreCase)) continue;
            if (manifest.TryGetValue(rel, out var hash) && Hash(f) == hash) File.Delete(f);
        }
        if (!legacy) File.Delete(Path.Combine(root, Marker));
        EmptyDirectories(root);
    }
    static void Closed(string root)
    {
        foreach (var name in new[] { "BardStudio", "python", "pythonw" })
            foreach (var p in Process.GetProcessesByName(name))
            {
                using (p)
                {
                    string file;
                    try { file = p.MainModule?.FileName; } catch { continue; }
                    if (file != null && file.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                        throw new IOException("Сначала закройте Bard Studio и остановите генерацию в Bridge.");
                }
            }
    }
    void Register(string root, string version)
    {
        var exe = Path.Combine(root, "BardStudio.exe");
        var shortcut = (IShellLinkW)Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("00021401-0000-0000-C000-000000000046"), true));
        try
        {
            shortcut.SetPath(exe);
            shortcut.SetWorkingDirectory(root);
            ((System.Runtime.InteropServices.ComTypes.IPersistFile)shortcut).Save(Link, true);
        }
        finally { Marshal.FinalReleaseComObject(shortcut); }
        using var key = Registry.CurrentUser.CreateSubKey(Key);
        key.SetValue("DisplayName", "Bard Studio");
        key.SetValue("DisplayVersion", version);
        key.SetValue("Publisher", "Bard Studio");
        key.SetValue("InstallLocation", root);
        key.SetValue("DisplayIcon", exe);
        key.SetValue("UninstallString", "\"" + Path.Combine(root, "BardMaintenance.exe") + "\"");
        key.SetValue("NoModify", 1);
        key.SetValue("NoRepair", 1);
    }
    void Forget()
    {
        Registry.CurrentUser.DeleteSubKey(Key, false);
        File.Delete(Link);
    }
    static string Backup(string root) => root + ".saved-" + DateTime.Now.ToString("yyyyMMdd-HHmmss") + "-" + Guid.NewGuid().ToString("N")[..6];
    internal void Migrate(string old)
    {
        Normal(old);
        var src = Path.Combine(old, "runs", "studio");
        if (!Directory.Exists(src)) return;
        Normal(Path.GetDirectoryName(src));
        Normal(Directory.CreateDirectory(Path.Combine(Home, "Projects")).FullName);
        var dest = Directory.CreateDirectory(Path.Combine(Home, "Projects", "Imported-" + Path.GetFileName(old))).FullName;
        Normal(dest);
        foreach (var f in Files(src))
        {
            var to = Path.Combine(dest, Path.GetRelativePath(src, f));
            var current = dest;
            foreach (var segment in Path.GetRelativePath(dest, Path.GetDirectoryName(to)).Split(Path.DirectorySeparatorChar))
                Normal(current = Directory.CreateDirectory(Path.Combine(current, segment)).FullName);
            if (File.Exists(to))
            {
                if (Hash(f) == Hash(to)) continue;
                to = Path.Combine(Path.GetDirectoryName(to), Path.GetFileNameWithoutExtension(to) + "-" + Hash(f)[..12] + Path.GetExtension(to));
                if (File.Exists(to) && Hash(f) == Hash(to)) continue;
            }
            File.Copy(f, to, false);
            if (Hash(f) != Hash(to)) throw new IOException("Не удалось проверить копию проекта.");
        }
    }
    internal string Install(string target, Action<string> extract, bool cleanOld = false, Action<string> status = null)
    {
        target = Path.TrimEndingDirectorySeparator(Path.GetFullPath(target));
        if (target.Equals(Home, StringComparison.OrdinalIgnoreCase) || Home.StartsWith(target + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new IOException("Выберите отдельную папку для программы.");
        var old = Root;
        var previous = InstalledVersion;
        if (old != null && !old.Equals(target, StringComparison.OrdinalIgnoreCase)) throw new IOException("Сначала удалите установленную версию.");
        if (old == null && (Directory.Exists(target) || File.Exists(target))) throw new IOException("Выберите новую папку. Существующая папка не изменена.");
        if (old != null && System.Version.Parse(previous) > System.Version.Parse(Version)) throw new IOException("Уже установлена более новая версия.");
        var manifest = old == null ? null : Manifest(old);
        if (old != null) Closed(old);
        if (old == null && File.Exists(Link)) throw new IOException("Ярлык Bard Studio уже существует. Переименуйте его перед установкой.");
        if (Directory.Exists(Home)) Normal(Home);
        if (target.StartsWith(Path.Combine(Home, "Projects") + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase) || target.Equals(Path.Combine(Home, "Projects"), StringComparison.OrdinalIgnoreCase)) throw new IOException("Выберите каталог вне библиотеки проектов.");
        var stage = target + ".install-" + Guid.NewGuid().ToString("N");
        var backup = Backup(target);
        var legacy = Legacy.ToList();
        if (legacy.Any(path => target.StartsWith(path + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))) throw new IOException("Выберите каталог вне старой версии.");
        var warnings = new List<string>();
        try
        {
            status?.Invoke("Распаковываю Studio и проверяю файлы…");
            extract(stage);
            Seal(stage);
            status?.Invoke("Копирую проекты в отдельную библиотеку…");
            foreach (var path in legacy)
            {

                Closed(path); Migrate(path);
            }
            if (old != null) { Migrate(old); Directory.Move(old, backup); }
            try
            {
                Directory.Move(stage, target);
                Register(target, Version);
            }
            catch
            {
                if (!Directory.Exists(stage) && Directory.Exists(target)) Directory.Move(target, stage);
                if (old != null) { Directory.Move(backup, old); Register(old, previous); }
                else Forget();
                throw;
            }
        }
        finally
        {
            if (Directory.Exists(stage)) Directory.Delete(stage, true);
        }
        void Clean(string path, Dictionary<string, string> map, bool former)
        {
            try { Retire(path, map, former); }
            catch (Exception ex) { warnings.Add(ex.Message); }
            if (Directory.Exists(path)) warnings.Add("Сохранены файлы в " + path);
        }
        if (old != null) Clean(backup, manifest, false);
        if (cleanOld) foreach (var path in legacy)
        {
            try
            {
                var saved = Backup(path);
                Directory.Move(path, saved);
                File.Delete(Path.Combine(Menu, "Bard Studio " + Path.GetFileName(path) + ".lnk"));
                Clean(saved, Manifest(target), true);
            }
            catch (Exception ex) { warnings.Add(ex.Message); }
        }
        return string.Join(Environment.NewLine, warnings);
    }
    internal string Remove(bool cache)
    {
        var root = Root ?? throw new IOException("Bard Studio не зарегистрирована.");
        var map = Manifest(root);
        Closed(root);
        Migrate(root);
        var saved = Backup(root);
        var version = InstalledVersion;
        Directory.Move(root, saved);
        try { Forget(); } catch { Directory.Move(saved, root); Register(root, version); throw; }
        var result = "Программа удалена. Проекты и настройки сохранены в " + Home;
        try
        {
            Retire(saved, map);
            if (cache)
            {
                var folder = Path.Combine(Home, "audio-cache-v26");
                if (Directory.Exists(folder))
                {
                    Normal(folder);
                    foreach (var f in new DirectoryInfo(folder).EnumerateFiles("*.f32"))
                        if (f.Name.Length == 68 && f.Name[..64].All(char.IsAsciiHexDigit) && !f.Attributes.HasFlag(FileAttributes.ReparsePoint)) f.Delete();
                }
            }
        }
        catch (Exception e) { result += "\n" + e.Message; }
        if (Directory.Exists(saved)) result += "\nСохранены дополнительные файлы в " + saved;
        return result;
    }
}

[ComImport, Guid("000214F9-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IShellLinkW
{
    void GetPath(); void GetIDList(); void SetIDList(); void GetDescription(); void SetDescription(); void GetWorkingDirectory();
    void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string path);
    void GetArguments(); void SetArguments(); void GetHotkey(); void SetHotkey(); void GetShowCmd(); void SetShowCmd(); void GetIconLocation(); void SetIconLocation(); void SetRelativePath(); void Resolve();
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
}
