using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using static BardStudio.Palette;

namespace BardStudio;

internal record Finding(int Index, int Other, int First, int Last, string Text);
internal record Transition(int First, int Last, int Boundary, double Score, string Text);
internal record Report(string Key, string[] Chords, Finding[] Issues, Finding[] Gaps, Transition[]? Transitions = null);

public partial class MainWindow
{
    internal sealed partial class Copilot
    {
        internal Window? ReviewWindow;
        internal Report? Analysis;
        internal async Task Analyze(bool producer = false)
        {
            if (work != null || ReviewWindow != null) return;
            StopAudio();
            if (Analysis == null)
            {
                var prefix = Path.Combine(Path.GetTempPath(), "bard-" + Guid.NewGuid());
                work = new(); inputs.IsEnabled = false; generate.Content = "Остановить";
                Notice("Проверяю гармонию и паузы во всех партиях…");
                try
                {
                    source.Song.Save(prefix + ".bard");
                    File.WriteAllText(prefix + ".json", "{\"review\":true}");
                    await Backend.Run(["-m", "bard.copilot", prefix + ".bard", prefix + ".json", prefix + ".out"], work.Token);
                    if (closed || work.IsCancellationRequested) return;
                    Analysis = JsonSerializer.Deserialize<Report>(File.ReadAllText(prefix + ".out"), Taste.Options) ?? throw new InvalidDataException();
                }
                catch (OperationCanceledException) { Notice("Анализ остановлен."); return; }
                catch (Exception ex) { Notice(ex.Message); return; }
                finally
                {
                    foreach (var ext in new[] { ".bard", ".json", ".out" }) File.Delete(prefix + ext);
                    work.Dispose(); work = null; inputs.IsEnabled = true; generate.Content = Result == null ? "Создать варианты" : "Ещё варианты";
                }
            }
            Notice("Анализ завершён. Выберите участок для сравнения.");
            var report = Analysis;
            var win = ReviewWindow = new Window { Title = "Neural Producer", Width = 865, Height = 570, MinWidth = 670, MinHeight = 440, Background = Ink(Bg), WindowStartupLocation = WindowStartupLocation.CenterOwner };
            var tabs = Row();
            var body = new StackPanel { Spacing = 5 };
            var scroll = new ScrollViewer { Content = body };
            var hint = Txt("", 12, Muted);
            string Name(int i) => Ru(source.Song.Tracks[i].Name);
            void Page(int mode, int page = 0)
            {
                tabs.Children.Clear(); body.Children.Clear(); scroll.Offset = default;
                var transitions = report.Transitions ?? [];
                var captions = new[] { "Гармония  ·  " + report.Chords.Length + " т.", "Конфликты  ·  " + report.Issues.Length, "Паузы  ·  " + report.Gaps.Length, "Переходы  ·  " + transitions.Length };
                for (int j = 0; j < 4; j++)
                {
                    int id = j;
                    var b = Btn(captions[j], () => Page(id));
                    if (mode == id) { b.Background = Ink("#21413E"); b.Foreground = Ink(Mint); }
                    tabs.Children.Add(b);
                }
                if (mode == 3)
                {
                    hint.Text = "Сначала показаны переходы с низкой оценкой. Сравните варианты на слух.";
                    if (transitions.Length == 0) body.Children.Add(Txt("Нужны границы секций или хотя бы девять тактов с нотами.", 14, Muted));
                    foreach (var t in transitions)
                    {
                        var row = Btn("", () => SelectTransition(t), "", "Сравнить три варианта перехода");
                        row.HorizontalAlignment = HorizontalAlignment.Stretch; row.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                        row.Content = Line("134,*,150,135", Txt($"К такту {t.Boundary}", 14, Text, true), Txt(t.Text, 14, Text), Txt($"Оценка {t.Score:0.0} / 100", 13, Muted), Txt("Сравнить →", 14, Mint, true));
                        body.Children.Add(row);
                    }
                    return;
                }
                hint.Text = mode switch { 0 => "Оценка по длительности нот. Знак ? означает, что трезвучие не определено.", 1 => "Долгие диссонансы и низкие унисоны могут быть намеренными. Проверьте их на слух.", _ => "Выберите паузу для заполнения. Звучащие и затянутые ноты сохранятся." };
                var found = mode == 1 ? report.Issues : report.Gaps;
                int count = mode == 0 ? (report.Chords.Length + 7) / 8 : found.Length;
                if (count == 0) body.Children.Add(Txt(mode == 1 ? "Длительных малых секунд и низких унисонов не найдено." : "Пустых тактов в звучащих партиях нет.", 14, Mint));
                if (count > 48) tabs.Children.Add(Row(Btn("‹", () => Page(mode, Math.Max(0, page - 1))), Txt($"{page + 1} / {(count + 47) / 48}"), Btn("›", () => Page(mode, Math.Min((count - 1) / 48, page + 1)))));
                for (int j = page * 48; j < Math.Min(count, page * 48 + 48); j++)
                {
                    if (mode == 0)
                    {
                        var cells = new List<Control> { Txt($"{j * 8 + 1:00}", 12, Muted) };
                        for (int k = j * 8; k < Math.Min(j * 8 + 8, report.Chords.Length); k++)
                        {
                            var c = report.Chords[k];
                            var cell = Txt(c, 14, c.Contains('?') ? Accent : Mint, true);
                            ToolTip.SetTip(cell, $"Такт {k + 1} · {c}"); cells.Add(cell);
                        }
                        body.Children.Add(PanelBox(Line("46,*,*,*,*,*,*,*,*", cells.ToArray()), new(12, 10)));
                    }
                    else
                    {
                        var f = found[j];
                        string range = f.First == f.Last ? $"{f.First}" : $"{f.First}–{f.Last}";
                        string name = Name(f.Index) + (f.Other > 0 ? " / " + Name(f.Other) : "");
                        var b = Btn("", () => SelectFinding(f), "", name + " · " + f.Text);
                        b.HorizontalAlignment = HorizontalAlignment.Stretch; b.HorizontalContentAlignment = HorizontalAlignment.Stretch;
                        b.Content = Line("82,*,240,100", Txt("Т. " + range, 13, Muted), Txt(name, 13, Text, true), Txt(f.Text, 12, Muted), Txt(mode == 1 ? "Проверить →" : "Заполнить →", 13, Mint));
                        body.Children.Add(b);
                    }
                }
            }
            Page(producer ? 3 : 0);
            win.Content = PanelBox(Stack("54,48,*,50", Line("*,Auto", Txt("Neural Producer", 22, Text, true), Txt("Вероятная тональность   " + report.Key, 14, Mint)), tabs, scroll, Line("*,Auto", hint, Btn("Закрыть", () => win.Close()))), new(20), Bg);
            try { await win.ShowDialog(this); } finally { ReviewWindow = null; }
        }
        internal void SelectTransition(Transition t)
        {
            musician.IsChecked = false;
            first.Text = t.First.ToString(); last.Text = t.Last.ToString();
            request.Text = $"Доработай переход к такту {t.Boundary}";
            ReviewWindow?.Close();
            Avalonia.Threading.Dispatcher.UIThread.Post(() => { if (!closed) _ = Generate(); });
        }
        internal void SelectFinding(Finding f)
        {
            musician.IsChecked = false; part.SelectedIndex = f.Index - 1;
            first.Text = f.First.ToString(); last.Text = (f.Other == 0 ? Math.Min(f.Last, f.First + 63) : f.Last).ToString();
            request.Text = f.Other == 0 ? "Заполни пустые такты" : "Исправь конфликты";
            InvalidateChoices();
            ReviewWindow?.Close();
        }
    }
}
