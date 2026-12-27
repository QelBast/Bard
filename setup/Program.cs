using System.IO.Compression;
using System.Reflection;
using System.Diagnostics;

if (!OperatingSystem.IsWindows()) return 1;
Console.OutputEncoding = System.Text.Encoding.UTF8;
bool test = args.Length == 2 && args[0] == "--extract";
string target = test ? Path.GetFullPath(args[1]) : Path.Combine(
    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Bard Studio", "5.4");
try
{
    Console.WriteLine("Bard Studio 5.4  ·  Windows x64\n" + target);
    if (Directory.Exists(target))
        throw new IOException("Папка уже существует. Сохраните свои проекты и переименуйте папку перед повторной установкой.");
    if (!test)
    {
        Console.WriteLine("Установка займёт около 1 ГБ. Нажмите Enter для установки или Esc для отмены.");
        if (Console.ReadKey(true).Key != ConsoleKey.Enter) return 0;
    }
    Console.WriteLine("Распаковываю редактор, модели и движок для CPU…");
    using var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("payload.zip");
    using var archive = new ZipArchive(stream, ZipArchiveMode.Read);
    if (archive.GetEntry("runtime/Lib/site-packages/defusedxml/ElementTree.py") == null)
        throw new InvalidDataException("В установщике отсутствует defusedxml. Используйте полную сборку Bard Studio 5.4.");
    var staging = target + "-" + Guid.NewGuid().ToString("N");
    archive.ExtractToDirectory(staging);
    var guides = Directory.CreateDirectory(Path.Combine(staging, "Manuals"));
    foreach (var product in new[]{"Studio","Bridge","Trainer"})
    {
        var name = $"Bard-{product}-RU.pdf";
        using var guide = Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
        using var output = File.Create(Path.Combine(guides.FullName, name));
        guide.CopyTo(output);
    }
    Directory.Move(staging, target);
    if (!test)
    {
        var exe = Path.Combine(target, "BardStudio.exe");
        var menu = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell", true));
        dynamic shortcut = shell.CreateShortcut(Path.Combine(menu, "Bard Studio 5.4.lnk"));
        shortcut.TargetPath = exe;
        shortcut.WorkingDirectory = target;
        shortcut.Save();
        Console.WriteLine("Готово. Открываю Bard Studio.");
        Process.Start(new ProcessStartInfo(exe){WorkingDirectory=target,UseShellExecute=true});
    }
    return 0;
}
catch(Exception ex)
{
    Console.Error.WriteLine(ex.Message);
    if (!test) Console.ReadKey(true);
    return 1;
}
