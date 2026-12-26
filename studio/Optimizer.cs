using System.Text.Json;
using Avalonia.Controls;
using static BardStudio.Palette;
namespace BardStudio;

internal record TrackLoad(double Load, double Forecast, Dictionary<Guid, double> Plugins, bool Frozen);
internal record Calibration(double Median, double P95);
public partial class StudioSession
{
    internal Dictionary<int, TrackLoad> Loads = new();
}
public partial class MainWindow
{
    bool calibrating;
    internal async Task Calibrate(bool manual)
    {
        if (calibrating || !File.Exists(Backend.Python)) return;
        calibrating = true;
        var file = Path.Combine(UserHome, "benchmark-v27.json");
        var temp = file + Guid.NewGuid() + ".tmp";
        try
        {
            Directory.CreateDirectory(UserHome);
            if (manual || !File.Exists(file))
            {
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(30));
                await Backend.Run(["-m", "bard.optimizer", temp], timeout.Token);
                File.Move(temp, file, true);
            }
            var result = JsonSerializer.Deserialize<Calibration>(File.ReadAllText(file), Taste.Options);
            if (result == null || result.P95 <= 0) throw new InvalidDataException();
            Adaptive.P95 = result.P95; ApplyDock();
        }
        catch (Exception) { Message("Тест ПК недоступен. Использую характеристики оборудования."); }
        finally { calibrating = false; File.Delete(temp); }
    }
    internal static int Recommend(StudioSession s) => s.Loads
         .Where(x => x.Key > 0 && x.Key < s.Song.Tracks.Count && s.Audible(x.Key) && !s.Frozen.ContainsKey(x.Key) && !x.Value.Frozen && x.Value.Forecast >= 1)
         .OrderByDescending(x => x.Value.Forecast).Select(x => x.Key).FirstOrDefault();
    async void PluginLoad(Window owner, int id)
    {
        var dlg = Popup("Нагрузка плагинов", 390);
        var rows = new StackPanel { Spacing = 7 };
        var load = session.Loads.GetValueOrDefault(id);
        foreach (var plugin in session.Rack(id).Where(p => p.Connected && !p.Bypass))
        {
            var value = load != null && load.Plugins.TryGetValue(plugin.Id, out double cost) ? $"{cost:0.000} %" : "—";
            rows.Children.Add(Line("*,120", Txt(plugin.Label, 14, Text, true), Txt(value, 14, Mint, true)));
        }
        dlg.Content = PanelBox(Stack("50,52,*,44", Txt(Ru(session.Song.Tracks[id].Name), 22, Text, true), Txt("Доля времени аудиоблока по последнему замеру. Замороженные плагины не запускаются.", 13, Muted), new ScrollViewer { Content = rows }, Btn("Готово", dlg.Close)), new(22), Bg);
        await dlg.ShowDialog(owner);
    }
}
