using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
namespace BardStudio;

public partial class MainWindow
{
    internal string DiagnosticText()
    {
        var cpu = "—";
        if (OperatingSystem.IsWindows()) try
            {
                using var key = Microsoft.Win32.Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
                cpu = key?.GetValue("ProcessorNameString")?.ToString()?.Trim() ?? cpu;
            }
            catch (UnauthorizedAccessException) { }
            catch (System.Security.SecurityException) { }
        using var proc = Process.GetCurrentProcess();
        var report = new StringBuilder();
        report.AppendLine($"Bard Studio 4.3 · {DateTime.Now:yyyy-MM-dd HH:mm}");
        report.AppendLine($"{RuntimeInformation.OSDescription} · {RuntimeInformation.ProcessArchitecture} · {cpu} · логических процессоров {Adaptive.Threads}");
        report.AppendLine($"Доступно среде .NET {Adaptive.Ram / (double)(1L << 30):0.0} ГиБ. Редактор без движка {proc.WorkingSet64 >> 20} МиБ, пик {proc.PeakWorkingSet64 >> 20} МиБ.");
        report.AppendLine($"Режим {layoutOptions.Profile} → {ModeTitle()}");
        report.AppendLine(Adaptive.P95 > 0 ? $"Тест ПК · P95 {Adaptive.P95:0.0} % времени аудиоблока" : "P95 нет данных. Запустите тест ПК.");
        report.AppendLine(Backend.LastGeneration > 0 ? $"Последняя генерация {Backend.LastGeneration:0.00} с" : "Генераций в этом сеансе нет.");
        report.AppendLine(playbackSamples > 0 ? $"Воспроизведение · замеров {playbackSamples}, последний {lastCost} %, пик {peakCost} %, пропусков {lastMiss}" : "Нет замеров. Проиграйте 30 секунд в Studio.");
        report.AppendLine($"Дорожек {session.Song.Tracks.Count - 1}, заморожено {session.Frozen.Count}, лимит кэша {layoutOptions.CacheMb} МиБ.");
        foreach (var pair in session.Loads.Where(x => x.Key > 0).OrderByDescending(x => x.Value.Load).Take(3))
            report.AppendLine($"№ {pair.Key} · {pair.Value.Load:0.0} % · плагинов {pair.Value.Plugins.Count}");
        if (lastMiss > 0 || peakCost >= 80 || Adaptive.P95 >= 55) report.AppendLine("Попробуйте экономный режим и заморозку тяжёлых партий. Повторите замер.");
        return report.ToString();
    }
}
