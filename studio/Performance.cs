using Avalonia.Platform.Storage;
using System.Security.Cryptography;
using System.Text.Json;
using Avalonia.Controls;
using static BardStudio.Palette;
namespace BardStudio;

internal sealed class Adaptive
{
    public static readonly int Threads = Environment.ProcessorCount;
    public static readonly long Ram = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
    public static double P95;
    public static bool Protected { get; private set; }
    public static string Hardware(int threads, long ram) => threads <= 4 || ram <= 6L << 30 ? "eco" : threads >= 12 && ram >= 16L << 30 ? "fast" : "balanced";
    public static string Resolve(string mode) => mode == "auto" ? (Protected || P95 >= 55 ? "eco" : P95 >= 30 && Hardware(Threads, Ram) == "fast" ? "balanced" : Hardware(Threads, Ram)) : mode == "fast" || mode == "eco" ? mode : "balanced";
    int previous, hot, good;
    public void Start() { previous = hot = good = 0; }
    public bool Observe(int cost, int misses)
    {
        var before = Protected;
        if (misses < previous) Start();
        if (misses > previous || cost >= 80) { hot += misses > previous ? 4 : 1; good = 0; }
        else { hot = 0; good = cost < 45 ? good + 1 : 0; }
        previous = misses;
        if (hot >= 4) Protected = true;
        if (good >= 120) Protected = false;
        return before != Protected;
    }
}

internal record CachedTrack(string Path, long Bytes, int Revision, ChannelMix Mix, string Routing);
public partial class StudioSession
{
    internal readonly Dictionary<int, CachedTrack> Frozen = new();
    internal string Routing(int i) => JsonSerializer.Serialize(Rack(i).Where(p => p.Connected).Select(p => new { p.Path, p.Name, p.Id, p.Bypass, p.Values, p.Defaults, updated = File.GetLastWriteTimeUtc(p.Path) }));
    internal ChannelMix FixedMix(int i) => Mix(i) with { Level = 85, Pan = 0 };
    internal string StemKey(int i)
    {
        var t = Song.Tracks[i];
        var curves = t.Curves.Where(x => x.Key != "level" && x.Key != "pan").OrderBy(x => x.Key);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var mix = FixedMix(i);
        hash.AppendData(JsonSerializer.SerializeToUtf8Bytes(new { schema = 29, i, Song.Ppq, Song.Tempo, Song.End, t.Role, t.Name, t.Notes, curves, mix = mix with { Sample = null }, mix.Sample?.Root, mix.Sample?.Channels, mix.Sample?.OneShot, routing = Routing(i) }));
        if (mix.Sample != null) hash.AppendData(mix.Sample.Pcm);
        return Convert.ToHexString(hash.GetHashAndReset());
    }
    internal bool ValidateFrozen(bool force = false)
    {
        var count = Frozen.Count;
        foreach (var (i, item) in Frozen.ToArray())
        {
            if (i >= Song.Tracks.Count) { Frozen.Remove(i); continue; }
            var mix = FixedMix(i);
            if (!force && item.Revision == Revision && mix == item.Mix && (Rack(i).Count == 0 ? item.Routing == "[]" : item.Routing == Routing(i))) continue;
            var file = new FileInfo(item.Path);
            if (!file.Exists || file.Length != item.Bytes || Path.GetFileNameWithoutExtension(item.Path) != StemKey(i))
                Frozen.Remove(i);
            else Frozen[i] = item with { Revision = Revision, Mix = mix, Routing = Routing(i) };
        }
        return count != Frozen.Count;
    }
}

internal sealed class AudioCache(string root)
{
    public const long MiB = 1048576;
    public static long Estimate(Song song) => 8 * (long)Math.Round(song.Tracks[0].End * (44100d * song.Tempo / (song.Ppq * 1e6)));
    public long Free => new DriveInfo(Path.GetPathRoot(root)!).AvailableFreeSpace;
    public FileInfo[] Files()
    {
        if (!Directory.Exists(root)) return [];
        if (File.GetAttributes(root).HasFlag(FileAttributes.ReparsePoint)) throw new IOException("Укажите обычную папку для кэша.");
        return new DirectoryInfo(root).EnumerateFiles("*.f32").Where(f => f.Name.Length == 68 && f.Name[..64].All(char.IsAsciiHexDigit) && !f.Attributes.HasFlag(FileAttributes.ReparsePoint)).OrderBy(f => f.LastWriteTimeUtc).ToArray();
    }
    public long Trim(StudioSession s, long target)
    {
        var files = Files();
        long total = files.Sum(f => f.Length);
        foreach (var f in files)
        {
            if (total <= target) break;
            if (s.Frozen.Values.Any(c => c.Path.Equals(f.FullName, StringComparison.OrdinalIgnoreCase))) continue;
            try { long bytes = f.Length; f.Delete(); total -= bytes; } catch (IOException) { }
        }
        return total;
    }
    internal async Task<bool> Freeze(StudioSession s, int i, int quota, CancellationToken ct)
    {
        long bytes = Estimate(s.Song);
        long limit = quota * MiB;
        if (bytes <= 0 || bytes > limit) throw new IOException("Для партии нужен больший лимит кэша.");
        if (s.Rack(i).Any(p => !p.Connected && !p.Bypass)) throw new InvalidOperationException("Сначала подключите или отключите плагины партии в «Тембрах».");
        Directory.CreateDirectory(root);
        var key = s.StemKey(i);
        var path = Path.Combine(root, key + ".f32");
        var cached = Files().Any(f => f.FullName == path && f.Length == bytes);
        if (cached && Files().Sum(f => f.Length) > limit) throw new IOException("Сначала освободите кэш или увеличьте лимит.");
        if (!cached)
        {
            ct.ThrowIfCancellationRequested();
            if (s.Frozen.Where(x => x.Key != i).Sum(x => x.Value.Bytes) + bytes > limit) throw new IOException("Лимит занят активными партиями. Увеличьте его или разморозьте другую партию.");
            if (Trim(s, limit - bytes) > limit - bytes) throw new IOException("Разморозьте другую партию или увеличьте лимит.");
            if (Free < bytes + 1024 * MiB + 2L * (s.Mix(i).Sample?.Pcm.Length ?? 0)) throw new IOException("Для заморозки нужен резерв 1 ГБ на диске.");
            var temp = Path.Combine(root, Guid.NewGuid().ToString("N"));
            try
            {
                var snapshot = s.Song with { StudioMix = new() { [i] = s.Mix(i) }, HookComposer = null };
                snapshot.Save(temp + ".bard");
                File.WriteAllText(temp + ".json", JsonSerializer.Serialize(Player.Channels(s, i)[i]));
                await Backend.Run(["-m", "bard.freeze", temp + ".bard", temp + ".part", i.ToString(), temp + ".json"], ct);
                ct.ThrowIfCancellationRequested();
                if (new FileInfo(temp + ".part").Length != bytes || s.StemKey(i) != key) throw new IOException("Партия изменилась. Повторите заморозку.");
                File.Move(temp + ".part", path, true);
            }
            finally { foreach (var ext in new[] { ".bard", ".json", ".part" }) File.Delete(temp + ext); }
        }
        File.SetLastWriteTimeUtc(path, DateTime.UtcNow);
        s.Frozen[i] = new(path, bytes, s.Revision, s.FixedMix(i), s.Routing(i));
        return cached;
    }
}

public partial class MainWindow
{
    internal readonly AudioCache Cache = new(Path.Combine(UserHome, "audio-cache-v26"));
    readonly Adaptive adaptive = new();
    int lastCost, lastMiss, playbackSamples, peakCost;
    DateTime nextCheck;
    string ModeTitle() => Backend.Cpu == "eco" ? "Экономный" : Backend.Cpu == "fast" ? "Быстрый" : "Баланс";
    void ObserveLoad()
    {
        if (!player.Live || DateTime.UtcNow < nextCheck) return;
        nextCheck = DateTime.UtcNow.AddMilliseconds(250);
        lastCost = player.Cost; lastMiss = player.Underruns; playbackSamples++; peakCost = Math.Max(peakCost, lastCost);
        if (layoutOptions.Profile == "auto" && adaptive.Observe(lastCost, lastMiss)) ApplyDock();
    }
    ComboBox PerformanceModes()
    {
        string[] modes = ["auto", "eco", "balanced", "fast"];
        var combo = List(["Авто", "Экономный · 1 поток", "Баланс · 2 потока", "Быстрый · до 4 потоков"], Math.Max(0, Array.IndexOf(modes, layoutOptions.Profile)));
        combo.SelectionChanged += (_, _) => { if (combo.SelectedIndex >= 0) Arrange(layoutOptions with { Profile = modes[combo.SelectedIndex] }); };
        return combo;
    }
    static long DiskUsage(string path)
    {
        if (!Directory.Exists(path)) return 0;
        return new DirectoryInfo(path).EnumerateFiles("*", new EnumerationOptions { RecurseSubdirectories = true, IgnoreInaccessible = true, AttributesToSkip = FileAttributes.ReparsePoint }).Sum(x => x.Length);
    }
    internal async Task PerformanceDialog()
    {
        if (job != null) return;
        Stop();
        var dlg = Popup("Производительность и кэш", 708);
        var advice = Txt("", 13, Mint, true);

        var rows = new StackPanel { Spacing = 4 };
        var status = Txt("Заморозка действует до правки партии или закрытия проекта.", 13, Muted);
        var info = Txt("", 13, Mint, true);
        var bench = Btn("Тест ПК", async () => { await Calibrate(true); RefreshInfo(); });
        var saveReport = Btn("Отчёт TXT", async () =>
        {
            try
            {
                var file = await dlg.StorageProvider.SaveFilePickerAsync(new() { Title = "Диагностика Bard", SuggestedFileName = "Bard-PC.txt", DefaultExtension = "txt", FileTypeChoices = [FilePickerFileTypes.TextPlain] });
                if (file == null) return;
                await using var stream = await file.OpenWriteAsync();
                stream.SetLength(0);
                await using var writer = new StreamWriter(stream, System.Text.Encoding.UTF8);
                await writer.WriteAsync(DiagnosticText());
                status.Text = "Отчёт сохранён. Передайте его разработчику вручную.";
            }
            catch (Exception) { status.Text = "Не удалось сохранить отчёт. Выберите другую папку."; }
        });
        var storage = Txt("Считаю размер проектов…", 12, Muted);
        var size = Txt("", 13, Text, true);
        var modes = PerformanceModes();
        int[] limits = [128, 256, 512, 1024, 2048, 4096];
        var current = Array.IndexOf(limits, layoutOptions.CacheMb);
        var quota = List(limits.Select(x => x + " МБ").ToArray(), current >= 0 ? current : 2);
        var clear = Btn("Удалить неиспользуемый кэш", () => { }, "plain");
        var close = Btn("Готово", () => { if (job != null) job.Cancel(); else dlg.Close(); }, "primary");
        void RefreshInfo()
        {
            info.Text = $"{Adaptive.Threads} потоков   ·   {Adaptive.Ram / (double)(1L << 30):0.#} ГБ   ·   {ModeTitle()}   ·   Аудио {(session.Loads.Count > 0 ? session.Loads.Values.Sum(x => x.Load) : lastCost):0.#} %   ·   Пропуски {lastMiss}   ·   Тест {(Adaptive.P95 > 0 ? Adaptive.P95.ToString("0.#") + " %" : "—")}";
        }
        void UpdateRows()
        {
            rows.Children.Clear(); RefreshInfo();
            session.ValidateFrozen(true);
            var best = Recommend(session);
            advice.Text = best > 0 ? $"Для разгрузки заморозьте «{Ru(session.Song.Tracks[best].Name)}». Прогноз {session.Loads[best].Forecast:0.0} % на ближайшие 2 с." : session.Loads.Count == 0 ? "Включите воспроизведение для замера нагрузки партий." : "Сейчас можно обойтись без заморозки.";
            var mb = AudioCache.Estimate(session.Song) / (double)AudioCache.MiB;
            size.Text = $"Кэш {Cache.Files().Sum(x => x.Length) / (double)AudioCache.MiB:0.#} МБ   ·   Свободно {Cache.Free / (double)(1L << 30):0.#} ГБ";
            for (int i = 1; i < session.Song.Tracks.Count; i++)
            {
                int id = i;
                bool frozen = session.Frozen.ContainsKey(id);
                var action = Btn(frozen ? "Разморозить" : "Заморозить", () => _ = Toggle(id));
                action.HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Stretch;
                var count = session.Rack(id).Count(p => p.Connected && !p.Bypass);
                var load = session.Loads.GetValueOrDefault(id);
                var detail = Btn($"{count} VST3", () => PluginLoad(dlg, id), "plain");
                detail.IsEnabled = count > 0;
                var measured = load != null && frozen == load.Frozen;
                rows.Children.Add(Line("*,80,100,105,140", Txt(Ru(session.Song.Tracks[id].Name), 14, Hue(id), true), Txt(measured ? $"{load!.Load:0.00} %" : "—", 13, id == best ? Mint : Text), detail, Txt(frozen ? $"❄ {mb:0.#} МБ" : $"≈ {mb:0.#} МБ", 13, frozen ? Mint : Muted), action));
            }
        }
        void Draw() { try { UpdateRows(); } catch (Exception e) { status.Text = e.Message; } }
        async Task Toggle(int i)
        {
            if (job != null) return;
            if (session.Frozen.Remove(i)) { status.Text = "Снова звучат инструмент и эффекты. Кэш можно использовать повторно."; Draw(); return; }
            job = new();
            bench.IsEnabled = rows.IsEnabled = quota.IsEnabled = clear.IsEnabled = modes.IsEnabled = false;
            close.Content = "Отмена"; status.Text = "Записываю партию вместе с эффектами…";
            try
            {
                var reused = await Cache.Freeze(session, i, limits[quota.SelectedIndex], job.Token);
                status.Text = reused ? "Партия восстановлена из кэша." : "Готово. Громкость и панораму можно менять в микшере.";
            }
            catch (OperationCanceledException) { status.Text = "Заморозка отменена."; }
            catch (Exception e) { status.Text = e.Message; }
            finally { job.Dispose(); job = null; bench.IsEnabled = rows.IsEnabled = quota.IsEnabled = clear.IsEnabled = modes.IsEnabled = true; close.Content = "Готово"; Draw(); }
        }
        dlg.Closing += (_, e) => { if (job != null) { job.Cancel(); e.Cancel = true; } };
        clear.Click += (_, _) => { try { Cache.Trim(session, 0); Draw(); status.Text = "Активные партии и проекты сохранены."; } catch (Exception e) { status.Text = e.Message; } };
        quota.SelectionChanged += (_, _) =>
        {
            if (quota.SelectedIndex < 0) return;
            var n = limits[quota.SelectedIndex];
            try
            {
                if (session.Frozen.Values.Sum(v => v.Bytes) > n * AudioCache.MiB) throw new IOException("Сначала разморозьте часть партий.");
                if (Cache.Trim(session, n * AudioCache.MiB) > n * AudioCache.MiB) throw new IOException("Кэш используется. Повторите позже.");
                Arrange(layoutOptions with { CacheMb = n }); Draw();
            }
            catch (Exception e) { quota.SelectedIndex = Array.IndexOf(limits, layoutOptions.CacheMb); status.Text = e.Message; }
        };
        modes.SelectionChanged += (_, _) => RefreshInfo();
        dlg.Content = PanelBox(Stack("50,32,42,35,*,48,30,35,48",
            Line("*,95,175", Txt("Производительность и кэш", 22, Text, true), bench, modes), info,
            advice,
            Line("*,80,100,105,140", Txt("Партия", 12, Muted), Txt("Аудио", 12, Muted), Txt("Плагины", 12, Muted), Txt("Аудиокэш", 12, Muted), Txt("Действие", 12, Muted)),
            new ScrollViewer { Content = rows }, Line("*,64,130", size, Txt("Лимит", 13, Muted), quota), storage, status,
            Line("Auto,Auto,*,Auto", clear, saveReport, new Border(), close)), new(22), Bg);
        Draw();
        async Task Scan()
        {
            try
            {
                var sizes = await Task.Run(() => (DiskUsage(Path.Combine(UserHome, "versions")), DiskUsage(Path.Combine(Backend.Root, "runs", "studio"))));
                storage.Text = $"Версии {sizes.Item1 / (double)AudioCache.MiB:0.#} МБ   ·   Генерации {sizes.Item2 / (double)AudioCache.MiB:0.#} МБ   ·   В лимит кэша не входят";
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { storage.Text = "Не удалось измерить объём проектов."; }
        }
        _ = Scan();
        await dlg.ShowDialog(this);
        displayedTrack = 0; Refresh();
    }
}
