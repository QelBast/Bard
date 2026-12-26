using Avalonia;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Platform.Storage;
using System.Runtime.InteropServices;
using System.Text.Json;
using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow
{
    readonly StackPanel mixer = new() { Spacing = 4 };
    readonly Button switchMix = new(), switchCreate = new();
    readonly Button variant, preview;
    int displayedTrack;
    [DllImport("winmm.dll", CharSet = CharSet.Unicode)]
    static extern bool PlaySound(string? file, nint module, uint flags);
    string? previewFile;

    void StopPreview()
    {
        if (previewFile == null) return;
        PlaySound(null, 0, 0);
        File.Delete(previewFile);
        previewFile = null;
        preview.Content = "Фрагмент";
    }

    Control Sidebar()
    {
        switchCreate.Content = "Генератор";
        switchMix.Content = "Микшер";
        var director = Btn("Song Director", () => _ = OpenDirector(), "", "Создать и сравнить три лучших аранжировки");
        director.VerticalContentAlignment = VerticalAlignment.Center; director.Height = 43; director.Padding = new(5, 0); director.HorizontalAlignment = HorizontalAlignment.Stretch;
        director.Foreground = Ink(Mint); director.Background = Ink("#21413E");
        var create = Stack("*,Auto", new ScrollViewer { Content = parameters }, new Border { Padding = new(0, 10, 0, 0), Child = Line("136,*", generate, director) });
        var mix = new ScrollViewer { Content = mixer };
        var instruments = new ScrollViewer { Content = library };
        void Switch(bool showMix, bool sound = false)
        {
            create.IsVisible = !showMix && !sound; instruments.IsVisible = sound;
            sounds.Classes.Set("tabOn", sound); if (sound) LibraryView();
            mix.IsVisible = showMix;
            switchCreate.Classes.Set("tabOn", !showMix && !sound);
            switchMix.Classes.Set("tabOn", showMix);
            if (showMix) DrawMixer();
            if (session.Song != null) Reveal(sound ? instruments : showMix ? mix : create);
        }
        foreach (var b in new[] { switchCreate, sounds, switchMix })
        {
            b.HorizontalAlignment = HorizontalAlignment.Stretch;
            b.Height = 35; b.VerticalContentAlignment = VerticalAlignment.Center; b.Padding = new Thickness(3, 0); b.FontSize = 12;
        }
        switchCreate.Click += (_, _) => Switch(false);
        switchMix.Click += (_, _) => Switch(true);
        sounds.Click += (_, _) => Switch(false, true);
        Switch(false);
        return Stack("48,*", new Border { VerticalAlignment = VerticalAlignment.Top, Child = Line("1.19*,*,*", switchCreate, sounds, switchMix) }, new Grid { Children = { create, mix, instruments } });
    }

    void DrawMixer()
    {
        displayedTrack = session.Index;
        mixer.Children.Clear();
        mixer.Children.Add(Btn("Производительность и кэш", () => _ = PerformanceDialog()));
        mixer.Children.Add(Btn("Стиль сведения", () => _ = ProductionDialog()));
        mixer.Children.Add(Line("*,Auto", Txt("Громкость", 14, Text, true), Txt("%", 12, Muted)));
        for (int i = 1; i < session.Song.Tracks.Count; i++)
        {
            int index = i;
            var label = Btn((session.Frozen.ContainsKey(i) ? "❄ " : "") + Ru(session.Song.Tracks[i].Name), () => { StopPreview(); session.Choose(index, session.Cursor); Refresh(); }, "plain");
            label.Padding = new Thickness(0); label.VerticalContentAlignment = VerticalAlignment.Center;
            label.HorizontalContentAlignment = HorizontalAlignment.Left;
            label.Foreground = Ink(Hue(i));
            label.FontSize = 12;
            label.FontWeight = i == session.Index ? Avalonia.Media.FontWeight.Bold : Avalonia.Media.FontWeight.Normal;
            var level = Fader(0, 120, session.Mix(i).Level);
            var value = Txt(session.Mix(i).Level.ToString(), 12);
            level.ValueChanged += (_, _) =>
            {
                int v = (int)Math.Round(level.Value);
                value.Text = v.ToString();
                session.SetMix(index, session.Mix(index) with { Level = v });
                StopPreview(); Refresh();
            };
            mixer.Children.Add(Line("99,*,25", label, level, value));
        }
        mixer.Children.Add(Rule());
        mixer.Children.Add(Txt(Ru(session.Part.Name), 16, Hue(session.Index), true));
        var ch = session.Index;
        void AddControl(string title, int min, int initial, Func<int, ChannelMix> update, int max = 100)
        {
            var slider = Fader(min, max, initial);
            var text = Txt(initial.ToString(), 12);
            slider.ValueChanged += (_, _) =>
            {
                int v = (int)Math.Round(slider.Value);
                text.Text = v.ToString();
                session.SetMix(ch, update(v)); StopPreview(); Refresh();
            };
            mixer.Children.Add(Line("96,*,30", Txt(title, 12, Muted), slider, text));
        }
        AddControl("Панорама", -100, session.Mix(ch).Pan, v => session.Mix(ch) with { Pan = v });
        AddControl("Эхо, %", 0, session.Mix(ch).Echo, v => session.Mix(ch) with { Echo = v });
        AddControl("Низ, дБ", -12, session.Mix(ch).Low, v => session.Mix(ch) with { Low = v }, 12);
        AddControl("Середина, дБ", -12, session.Mix(ch).Mid, v => session.Mix(ch) with { Mid = v }, 12);
        AddControl("Верх, дБ", -12, session.Mix(ch).High, v => session.Mix(ch) with { High = v }, 12);
        AddControl("Компрессия, %", 0, session.Mix(ch).Compression, v => session.Mix(ch) with { Compression = v });
        mixer.Children.Add(Btn("Инструмент и плагины", () => sounds.RaiseEvent(new Avalonia.Interactivity.RoutedEventArgs(Button.ClickEvent))));
        mixer.Children.Add(Txt("Уровни слышны сразу и входят в WAV.", 12, Muted));
        mixer.Children.Add(Btn("Экспортировать WAV", async () => await RenderAudio(true)));
    }

    static Slider Fader(int min, int max, int value) => new() { Minimum = min, Maximum = max, Value = value, Height = 44, Margin = new Thickness(0, -4, 0, -4), IsSnapToTickEnabled = true, TickFrequency = 1 };

    internal async Task RenderAudio(bool full, string? output = null, bool stems = false)
    {
        if (job != null) { if (!full) job.Cancel(); return; }
        if (!full && previewFile != null) { StopPreview(); return; }
        string prefix = Path.Combine(Path.GetTempPath(), "bard-" + Guid.NewGuid());
        var wave = prefix + (stems ? ".zip" : ".wav");
        try
        {
            Stop();
            if (full && (output ??= await Pick(stems ? "zip" : "wav", stems ? "Сохранить дорожки WAV" : "Сохранить стереомикс", name)) == null) return;
            if (!File.Exists(Backend.Python)) throw new InvalidOperationException("Для синтеза звука установите полную сборку Bard Studio.");
            job = new();
            sounds.IsEnabled = library.IsEnabled = workspace.IsEnabled = parameters.IsEnabled = mixer.IsEnabled = generate.IsEnabled = false;
            preview.Content = "Отмена";
            Message(stems ? "Записываю отдельные дорожки WAV…" : full ? "Записываю стереомикс…" : "Готовлю звук видимых тактов…");
            var song = session.Song;
            session.ValidateFrozen(true);
            var channels = Player.Channels(session);
            int first = full ? 0 : session.Page * song.Bar, last = full ? song.End : Math.Min(song.End, first + session.Bars * song.Bar);
            song.Save(prefix + ".bard");
            File.WriteAllText(prefix + ".json", JsonSerializer.Serialize(new { channels, first, last, stems }));
            await Backend.Run(["-m", "bard.preview", prefix + ".bard", wave, prefix + ".json"], job.Token);
            if (full)
            {
                File.Move(wave, output!, true); Message((stems ? "Дорожки сохранены в " : "Стереомикс сохранён в ") + output);
            }
            else
            {
                if (!PlaySound(wave, 0, 0x20003)) throw new InvalidOperationException("Проверьте устройство вывода звука.");
                previewFile = wave; preview.Content = "Стоп";
                Message($"Звучат такты {session.Page + 1}–{last / song.Bar} с настройками микшера.");
                var duration = TimeSpan.FromSeconds((last - first) * song.Tempo / 1e6 / song.Ppq);
                Avalonia.Threading.DispatcherTimer.RunOnce(() => { if (previewFile == wave) { StopPreview(); Message(Hint); } }, duration);
            }
        }
        catch (OperationCanceledException) { Message("Обработка звука отменена."); }
        catch (Exception ex) { Message(ex.Message); }
        finally
        {
            job?.Dispose(); job = null;
            sounds.IsEnabled = library.IsEnabled = workspace.IsEnabled = parameters.IsEnabled = mixer.IsEnabled = generate.IsEnabled = true;
            if (previewFile != wave) { File.Delete(wave); preview.Content = "Фрагмент"; }
            File.Delete(prefix + ".bard"); File.Delete(prefix + ".json");
        }
    }
}
