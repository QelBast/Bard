using Avalonia;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

public partial class MainWindow
{
    internal Window? TranscriptionWindow;
    internal async Task TranscriptionOptions(string source)
    {
        var dlg = TranscriptionWindow = new Window { Title = "Аудио в MIDI", Width = 540, Height = 370, CanResize = false, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var sourceType = List(["Весь микс", "Мелодия и аккорды", "Бас", "Ударные"], 0);
        var bpm = new TextBox { PlaceholderText = "Авто" };
        var sensitivity = new Slider { Minimum = 0, Maximum = 100, Value = 50 };
        var value = Txt("50 %", 14, Mint);
        sensitivity.ValueChanged += (_, _) => value.Text = $"{sensitivity.Value:0} %";
        var hint = Txt("Если темп вдвое ниже ожидаемого, укажите BPM вручную.", 13, Muted);
        int speed = 0;
        void Accept()
        {
            speed = 0;
            if (!string.IsNullOrWhiteSpace(bpm.Text) && (!int.TryParse(bpm.Text, out speed) || speed < 40 || speed > 240))
            {
                hint.Text = "Укажите от 40 до 240 BPM или оставьте поле пустым.";
                return;
            }
            dlg.Close(true);
        }
        dlg.Content = PanelBox(Stack("40,34,46,46,45,36,52",
            Txt("Аудио в MIDI", 23, Text, true), Txt(Path.GetFileName(source), 14, Mint),
            Line("170,*", Txt("Распознать", 15), sourceType),
            Line("170,*", Txt("Темп, BPM", 15), bpm),
            Line("170,*,52", Txt("Чувствительность", 15), sensitivity, value),
            hint, Line("*,Auto,Auto", Txt("До 10 минут  ·  4/4", 13, Muted), Btn("Отмена", () => dlg.Close(false), "plain"), Btn("Распознать", Accept, "primary"))), new(22), Bg);
        if (!await dlg.ShowDialog<bool>(this)) return;
        if (session.Dirty && !await Confirm("Открыть результат вместо проекта с несохранёнными правками?")) return;
        await Transcribe(source, sourceType.SelectedIndex, speed, (int)sensitivity.Value);
    }
    async Task PickAudio43()
    {
        if (job != null) return;
        try
        {
            var path = (await StorageProvider.OpenFilePickerAsync(new() { Title = "Выберите запись для распознавания", AllowMultiple = false, FileTypeFilter = [new("Аудио") { Patterns = ["*.wav", "*.mp3", "*.flac", "*.aif", "*.aiff"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path != null) await TranscriptionOptions(path);
        }
        catch (Exception ex) { Message(ex.Message); }
    }
    internal Task Transcribe(string path, int source, int bpm, int sensitivity) =>
        ProcessFile("transcribe", path, [source.ToString(), bpm.ToString(), sensitivity.ToString()], file =>
        {
            Load(file, Path.GetFileNameWithoutExtension(path)); SetView(1);
            Message($"Распознано нот — {session.Song.Tracks.Sum(t => t.Notes.Count)} · {session.Song.Bpm} BPM. Проверьте партии и выберите «Экспорт» → «MIDI · все партии».");
        });
}
