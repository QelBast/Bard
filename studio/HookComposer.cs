using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Threading;
using System.Text.Json;
using static BardStudio.Palette;
namespace BardStudio;

public record HookTake(double Total, double Rhythm, double Contour, double Expression, double Interaction, double Connection, int[][] Notes, double Base = 0, double Adjustment = 0);
public record HookTransfer(int Bar, string Role, bool Inverted, string Section, int[] Tokens);
public record HookReport(int Bar, int Winner, HookTake[] Candidates, HookTransfer[] Transfers, string? Genre = null, int? Tonic = null, string? Scale = null, int Examples = 0, bool Manual = false);

public partial class MainWindow
{
    internal static StudioSession HookPreview(HookTake take, int tempo)
    {
        var preview = new StudioSession();
        var song = Song.Blank();
        song.Tracks[0].Events[0] = JsonSerializer.SerializeToElement(new { type = "set_tempo", time = 0, tempo });
        song.Tracks[0] = song.Tracks[0] with { End = 7680 };
        song.Tracks[1] = song.Tracks[1] with { End = 7680, Notes = take.Notes.Select(n => new Tone(n[0] * 120, (n[0] + n[2]) * 120 - 16, n[1], 88, 0)).ToList() };
        preview.Open(song);
        preview.SetMix(1, new(85, 0, 0, "keys"));
        return preview;
    }
    static Canvas HookShape(HookTake take, string color)
    {
        var graph = new Canvas { Width = 192, Height = 44, VerticalAlignment = VerticalAlignment.Center };
        for (int i = 0; i < 4; i++)
        {
            var bar = new Border { Width = 1, Height = 44, Background = Ink("#475156") };
            Canvas.SetLeft(bar, i * 48); graph.Children.Add(bar);
        }
        int high = take.Notes.Max(n => n[1]);
        double scale = 40.0 / Math.Max(10, high - take.Notes.Min(n => n[1]));
        foreach (var n in take.Notes)
        {
            var note = new Border { Width = Math.Max(2, 3 * n[2] - 1), Height = 3, CornerRadius = new(1), Background = Ink(color) };
            Canvas.SetLeft(note, 3 * n[0]); Canvas.SetTop(note, (high - n[1]) * scale); graph.Children.Add(note);
        }
        return graph;
    }
    internal async Task HookDialog()
    {
        if (job != null) return;
        Stop();
        var song = session.Song;
        var report = song.HookComposer;
        if (report == null)
        {
            Message("Создайте трек с отбором мотива. Число вариантов задаётся в разделе «Мой вкус».");
            return;
        }
        if (report.Candidates is not { Length: >= 1 and <= 8 } || report.Winner < 1 || report.Winner > report.Candidates.Length ||
           report.Candidates.Any(t => t?.Notes is not { Length: >= 1 and <= 64 } || t.Notes.Any(n => n is not [>= 0 and < 64, >= 0 and <= 127, >= 1 and <= 64] || n[0] + n[2] > 64)) ||
           report.Transfers is not { Length: <= 256 } || report.Transfers.Any(t => t == null))
        {
            Message("Не удалось прочитать варианты мотива."); return;
        }
        var dlg = Popup("Главный мотив", 626);
        var takes = new StackPanel { Spacing = 6 };
        var links = new StackPanel { Spacing = 5 };
        var player = new Player();
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(60) };
        var hint = Txt("Сравните четыре такта в одном тембре. Проект останется без изменений.", 13, Muted);
        StudioSession? preview = null;
        void Silence()
        {
            timer.Stop(); player.Stop(); preview = null;
            hint.Text = "Прослушивание остановлено.";
        }
        timer.Tick += (_, _) =>
        {
            if (preview == null) return;
            player.Tick(preview);
            if (!player.Playing)
            {
                var error = player.Error; Silence(); hint.Text = error ?? "Фраза закончилась.";
            }
        };
        void Listen(int i)
        {
            Silence();
            try
            {
                preview = HookPreview(report.Candidates[i], song.Tempo);
                player.Start(preview, false, Environment.GetCommandLineArgs().Contains("--check"));
                timer.Start();
                hint.Text = $"Звучит вариант {i + 1}   ·   {song.Bpm} BPM";
            }
            catch (Exception e) { Silence(); hint.Text = e.Message; }
        }
        for (int i = 0; i < report.Candidates.Length; i++)
        {
            var t = report.Candidates[i]; int id = i;
            var win = i + 1 == report.Winner;
            var color = win ? Mint : Text;
            var total = Txt($"{(win ? "★  " : "")}{100 * t.Total:F1}", 16, win ? Mint : Accent, true);
            ToolTip.SetTip(total, $"Выразительность {t.Expression:P0} · Взаимодействие {t.Interaction:P0} · Связь фраз {t.Connection:P0} · Вкус {100 * t.Adjustment:+0.0;-0.0;0}\nКонтур {t.Contour:P0} · Ритм {t.Rhythm:P0}");
            takes.Children.Add(PanelBox(Line("76,205,76,76,85,*", Btn($"▶   {i + 1}", () => Listen(id)), HookShape(t, color),
                Txt($"{t.Rhythm:P0}", 14, color), Txt($"{t.Contour:P0}", 14, color), Txt($"{t.Expression:P0}", 14, color),
                total), new(10, 6), win ? "#183932" : "#23292D"));
        }
        int target = -1;
        void Link(int bar, string role, string title)
        {
            int track = song.Tracks.FindIndex(t => t.Role == role);
            if (track < 1 || bar < 1 || bar > song.End / song.Bar) return;
            links.Children.Add(Line("118,175,*", Btn("Такт " + bar, () => { target = track; dlg.Close(bar); }),
                Txt(Ru(song.Tracks[track].Name), 14, Mint, true), Txt(title, 13, Muted)));
        }
        Link(report.Bar, "lead", "Первое проведение");
        foreach (var step in report.Transfers) Link(step.Bar, step.Role, step.Inverted ? "Ответ с обращением интервалов" : "Ответ на новом аккорде");
        dlg.Closed += (_, _) => Silence();
        dlg.Content = PanelBox(Stack("44,34,30,252,40,*,44",
            Line("*,Auto", Txt("Главный мотив", 23, Text, true), Txt($"Выбран вариант {report.Winner} из {report.Candidates.Length}", 14, Mint, true)),
            hint, Line("84,207,76,76,85,*", Txt("Слушать", 12, Muted), Txt("Мелодия", 12, Muted), Txt("Ритм", 12, Muted), Txt("Контур", 12, Muted), Txt("Критик", 12, Muted), Txt("Из 100", 12, Muted)),
            new ScrollViewer { Content = takes }, Txt("Партии и такты при генерации", 16, Text, true),
            new ScrollViewer { Content = links },
            Line("*,Auto,Auto", Row(Btn("Сравнить и перестроить", () => dlg.Close(-1)), Txt($"Оценок учтено · {report.Examples}", 12, Mint)), Btn("Стоп", Silence), Btn("Закрыть", () => dlg.Close(0), "primary"))), new(22), Bg);
        int bar = await dlg.ShowDialog<int>(this);
        if (bar == -1) { await LearnHooks(); return; }
        if (target >= 1 && bar > 0 && session.Song == song)
        {
            zoom.SelectedIndex = 1; session.Choose(target, (bar - 1) * song.Bar);
            SetView(0); Refresh(); piano.Focus();
        }
    }
}
