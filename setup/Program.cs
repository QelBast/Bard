using System.IO.Compression;
using System.Reflection;
using System.Diagnostics;

internal static class Program
{
    static void Extract(string target)
    {
        if (Directory.Exists(target)) throw new IOException("Выберите новую папку для распаковки.");
        var assembly = Assembly.GetExecutingAssembly();
        using var stream = assembly.GetManifestResourceStream("payload.zip");
        using var archive = new ZipArchive(stream, ZipArchiveMode.Read);
        foreach (var name in new[] { "runtime/Lib/site-packages/defusedxml/ElementTree.py", "runtime/python.exe", "bard/harmony56.json", "BardStudio.exe" })
            if (archive.GetEntry(name) == null) throw new InvalidDataException("Нет файла " + name);
        archive.ExtractToDirectory(target);
        Directory.CreateDirectory(Path.Combine(target, "Manuals"));
        foreach (var file in new[] { "Bard-Studio-RU.pdf", "Bard-Bridge-RU.pdf", "Bard-Trainer-RU.pdf", "BardMaintenance.exe" })
        {
            using var input = assembly.GetManifestResourceStream(file);
            using var output = File.Create(Path.Combine(target, file.EndsWith(".pdf") ? "Manuals" : "", file));
            input.CopyTo(output);
        }
    }
    [STAThread]
    static int Main(string[] args)
    {
        if (args is ["--test-package", var folder])
        {
            var home = Path.GetFullPath(folder);
            if (Directory.Exists(home)) return 2;
            var probe = new Installation(home);
            var target = Path.Combine(home, "Проверка программы", "App");
            try
            {
                var old = Path.Combine(home, "5.5");
                Directory.CreateDirectory(Path.Combine(old, "runs", "studio"));
                Directory.CreateDirectory(Path.Combine(old, "bard"));
                File.WriteAllText(Path.Combine(old, "bard", "modern.py"), "demo");
                File.WriteAllText(Path.Combine(old, "BardStudio.exe"), "demo");
                File.WriteAllText(Path.Combine(old, "runs", "studio", "test.bard"), "keep");
                Task.Run(() => probe.Install(target, Extract, true)).GetAwaiter().GetResult();
                if (!File.Exists(probe.Link) || probe.Root != target || !File.Exists(Path.Combine(target, "bard", "harmony56.json"))) throw new InvalidDataException("Install");
                Task.Run(() => probe.Install(target, Extract)).GetAwaiter().GetResult();
                probe.Remove(false);
                if (Directory.Exists(target) || File.Exists(probe.Link) || probe.Root != null || File.ReadAllText(Path.Combine(home, "Projects", "Imported-5.5", "test.bard")) != "keep") throw new InvalidDataException("Remove");
                File.WriteAllText(Path.Combine(home, "result.txt"), "Full package OK");
                return 0;
            }
            catch (Exception ex) { File.WriteAllText(Path.Combine(home, "result.txt"), ex.ToString()); return 1; }
            finally { Microsoft.Win32.Registry.CurrentUser.DeleteSubKey(probe.Key, false); }
        }
        if (args is ["--extract", var path])
        {
            try { Extract(Path.GetFullPath(path)); return 0; }
            catch (Exception e) { File.WriteAllText(path + ".error", e.ToString()); return 1; }
        }
        using var mutex = new Mutex(true, @"Local\BardStudioSetup", out var owned);
        if (!owned) { MessageBox.Show("Установщик уже запущен."); return 1; }
        ApplicationConfiguration.Initialize();
        var app = new Installation();
        bool update = app.Root != null;
        var legacy = app.Legacy.Select(Path.GetFileName).ToArray();
        var form = new Form
        {
            Text = "Bard Studio  " + Installation.Version,
            StartPosition = FormStartPosition.CenterScreen,
            MaximizeBox = false,
            FormBorderStyle = FormBorderStyle.FixedDialog,
            AutoScaleMode = AutoScaleMode.Dpi,
            Font = new Font("Segoe UI", 10),
            ClientSize = new Size(630, 436),
            BackColor = Color.FromArgb(19, 24, 27),
            ForeColor = Color.White
        };
        Label TextAt(string text, int y, int height, float size = 10, bool accent = false)
        {
            var label = new Label { Text = text, Left = 30, Top = y, Width = 570, Height = height, Font = new Font("Segoe UI", size, accent ? FontStyle.Bold : FontStyle.Regular), ForeColor = accent ? Color.FromArgb(110, 231, 202) : Color.WhiteSmoke };
            form.Controls.Add(label); return label;
        }
        Button ButtonAt(string text, int x, int y, int w)
        {
            var b = new Button { Text = text, Left = x, Top = y, Width = w, Height = 36, FlatStyle = FlatStyle.Flat, BackColor = Color.FromArgb(44, 52, 56), ForeColor = Color.White };
            b.FlatAppearance.BorderSize = 0; form.Controls.Add(b); return b;
        }
        TextAt("BARD   /   STUDIO    " + Installation.Version, 22, 26, 11, true);
        TextAt(update ? "Обновление и восстановление" : "Установка Bard Studio", 54, 48, 20);
        TextAt(update ? "Установлена версия " + app.InstalledVersion + ". Закройте Studio и Bridge." : "Выберите папку для программы. Требуется около 1 ГБ.", 112, 28);
        var location = new TextBox { Left = 30, Top = 150, Width = update ? 570 : 438, Text = app.Root ?? Path.Combine(app.Home, "App"), ReadOnly = true };
        form.Controls.Add(location);
        var choose = ButtonAt("Изменить…", 480, 145, 120); choose.Visible = !update;
        choose.Click += (_, _) =>
        {
            using var dlg = new FolderBrowserDialog { Description = "Выберите папку для установки. В ней будет создана папка Bard Studio.", UseDescriptionForTitle = true };
            if (dlg.ShowDialog(form) == DialogResult.OK) location.Text = Path.Combine(dlg.SelectedPath, "Bard Studio");
        };
        TextAt(legacy.Length == 0 ? "Проекты, версии и настройки хранятся отдельно от программы." : "Скопирую проекты из версий " + string.Join(", ", legacy) + " в библиотеку.", 199, 46);
        var clean = new CheckBox { Text = "Убрать старые версии и их ярлыки после переноса", Left = 30, Top = 234, Width = 570, Height = 30, Visible = legacy.Length > 0 };
        form.Controls.Add(clean);
        var status = TextAt(legacy.Length == 0 ? "Библиотека проектов\n" + Path.Combine(app.Home, "Projects") : "Оригиналы проектов и отличающиеся файлы останутся в папках .saved рядом со старыми версиями.", 272, 68);
        var progress = new ProgressBar { Left = 30, Top = 343, Width = 570, Height = 5, Style = ProgressBarStyle.Marquee, Visible = false };
        form.Controls.Add(progress);
        var cancel = ButtonAt("Отмена", 30, 370, 116);
        var apply = ButtonAt(update ? "Обновить" : "Установить", 430, 370, 170);
        apply.BackColor = Color.FromArgb(110, 231, 202); apply.ForeColor = Color.FromArgb(14, 25, 24);
        bool busy = false;
        cancel.Click += (_, _) => form.Close();
        form.FormClosing += (_, e) => e.Cancel = busy;
        apply.Click += async (_, _) =>
        {
            var root = location.Text; var cleanup = clean.Checked;
            busy = true; progress.Visible = true; apply.Enabled = choose.Enabled = clean.Enabled = cancel.Enabled = false;
            try
            {
                var warnings = await Task.Run(() => app.Install(root, Extract, cleanup, text => form.BeginInvoke(() => status.Text = text)));
                busy = false; progress.Visible = false;
                if (warnings.Length > 0) MessageBox.Show(form, warnings, "Сохранённые файлы");
                if (MessageBox.Show(form, "Установка завершена. Открыть Bard Studio?", "Bard Studio", MessageBoxButtons.YesNo) == DialogResult.Yes)
                    Process.Start(new ProcessStartInfo(Path.Combine(root, "BardStudio.exe")) { WorkingDirectory = root, UseShellExecute = true });
                form.Close();
            }
            catch (Exception ex)
            {
                busy = false; progress.Visible = false; apply.Enabled = choose.Enabled = clean.Enabled = cancel.Enabled = true;
                status.Text = "Проверьте каталог и повторите попытку.";
                MessageBox.Show(form, ex.Message, "Bard Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        };
        if (args is ["--capture", var file])
        {
            form.ShowInTaskbar = false;
            form.Opacity = 0;
            form.Show();
            Application.DoEvents();
            using var image = new Bitmap(form.Width, form.Height);
            form.DrawToBitmap(image, new Rectangle(0, 0, form.Width, form.Height));
            image.Save(file, System.Drawing.Imaging.ImageFormat.Png);
            return 0;
        }
        Application.Run(form);
        return 0;
    }
}
