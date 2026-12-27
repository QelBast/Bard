using System.Diagnostics;
using Microsoft.Win32;

internal static class Program
{
    [STAThread]
    static int Main(string[] args)
    {
        if (args is ["--self-test", var path])
        {
            try { Test(path); return 0; }
            catch (Exception e) { File.WriteAllText(path + ".error", e.ToString()); return 1; }
        }
        try
        {
            var app = new Installation();
            if (args.Length == 0)
            {
                var tmp = Directory.CreateTempSubdirectory("BardRemove-").FullName;
                var copy = Path.Combine(tmp, "Remove.exe");
                File.Copy(Environment.ProcessPath, copy);
                Process.Start(new ProcessStartInfo(copy) { WorkingDirectory = tmp, ArgumentList = { "--remove", Environment.ProcessId.ToString() } });
                return 0;
            }
            if (args is not ["--remove", var pid]) return 1;
            try { Process.GetProcessById(int.Parse(pid)).WaitForExit(10000); } catch (ArgumentException) { }
            using var mutex = new Mutex(true, @"Local\BardStudioSetup", out var owned);
            if (!owned) throw new IOException("Установщик уже запущен.");
            ApplicationConfiguration.Initialize();
            var root = app.Root ?? throw new IOException("Программа уже удалена.");
            if (MessageBox.Show("Удалить Bard Studio из папки\n" + root + "?\n\nПроекты и настройки сохранятся.", "Bard Studio", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return 0;
            bool clear = MessageBox.Show("Очистить кэш замороженных дорожек?", "Bard Studio", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) == DialogResult.Yes;
            MessageBox.Show(app.Remove(clear), "Bard Studio");
            return 0;
        }
        catch (Exception e) { MessageBox.Show(e.Message, "Bard Studio"); return 1; }
    }

    static void Test(string path)
    {
        var home = Path.GetFullPath(path);
        if (Directory.Exists(home)) throw new IOException("Нужна новая папка");
        var app = new Installation(home);
        var target = Path.Combine(home, "Другой каталог", "Bard Studio");
        void Write(string root, string name, string text)
        {
            var file = Path.Combine(root, name);
            Directory.CreateDirectory(Path.GetDirectoryName(file));
            File.WriteAllText(file, text);
        }
        void Populate(string root)
        {
            Write(root, "BardStudio.exe", "demo");
            Write(root, "BardMaintenance.exe", "demo");
            Write(root, @"bard\modern.py", "code");
            Write(root, @"runs\model.pt", "weights");
        }
        void Check(bool ok) { if (!ok) throw new Exception("Проверка не пройдена"); }
        var legacy = Path.Combine(home, "5.0");
        Populate(legacy);
        Write(legacy, @"runs\studio\demo\track.bard", "original");
        Write(home, "workspace.json", "settings");
        Write(legacy, "manual.mid", "mine");
        try
        {
            app.Install(target, Populate, true);
            Check(File.Exists(app.Link) && app.Root == target && !Directory.Exists(legacy));
            var migrated = Path.Combine(home, @"Projects\Imported-5.0\demo\track.bard");
            Check(File.ReadAllText(migrated) == "original");
            Write(target, "manual.mid", "personal");
            Write(target, @"runs\model.pt", "custom");
            try { app.Install(target, p => { Populate(p); throw new InvalidDataException(); }); throw new Exception("Expected failure"); } catch (InvalidDataException) { }
            Check(File.ReadAllText(Path.Combine(target, "manual.mid")) == "personal");
            app.Install(target, Populate);
            var previous = Directory.GetDirectories(Path.GetDirectoryName(target), "Bard Studio.saved-*").Single();
            Check(File.ReadAllText(Path.Combine(previous, "manual.mid")) == "personal");
            Check(File.ReadAllText(Path.Combine(previous, @"runs\model.pt")) == "custom");
            var cached = Path.Combine("audio-cache-v26", new string('a', 64) + ".f32");
            Write(home, cached, "audio"); Write(home, @"audio-cache-v26\music.wav", "mine");
            app.Remove(true);
            Check(!File.Exists(app.Link) && app.Root == null && !Directory.Exists(target));
            Check(File.Exists(migrated) && File.Exists(Path.Combine(home, "workspace.json")) && !File.Exists(Path.Combine(home, cached)) && File.Exists(Path.Combine(home, @"audio-cache-v26\music.wav")));
            File.WriteAllText(Path.Combine(home, "result.txt"), "OK: install, migration, repair, preservation, uninstall, cache");
        }
        finally { Registry.CurrentUser.DeleteSubKey(app.Key, false); }
    }
}
