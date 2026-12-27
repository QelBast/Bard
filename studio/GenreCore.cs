using System.Text.Json;
using System.Text.RegularExpressions;
using Avalonia.Controls;
using Avalonia.Platform.Storage;
using static BardStudio.Palette;

namespace BardStudio;

public partial record Recipe
{
    record Profile(string id, string label, int default_bpm, string scale, string[]? aliases);
    static readonly Profile[] Catalog = JsonSerializer.Deserialize<Profile[]>(typeof(Recipe).Assembly.GetManifestResourceStream("genres.json")!)!;
    public static readonly string[] Genres = Catalog.Select(p => p.id).ToArray(), Labels = Catalog.Select(p => p.label).ToArray();
    public static readonly int[] Tempos = Catalog.Select(p => p.default_bpm).ToArray();
    internal static int GenreIndex(string text)
    {
        var s = Regex.Replace(text.ToLowerInvariant(), @"[\s-]+", " ");
        HashSet<int> matches = [];
        var aliases = Catalog.SelectMany((p, i) => (p.aliases ?? [p.label.ToLowerInvariant()]).Append(p.id.Replace('-', ' ')).Select(a => (a, i)))
            .Concat(new (string a, int i)[] { ("риддим", 8), ("ридим", 8), ("riddim", 8), ("тех хаус", 4), ("тек хаус", 4), ("тэк хаус", 4), ("техно", 1), ("транс", 2), ("хаус", 0), ("house", 0), ("днб", 3) });
        foreach (var (alias, index) in aliases.OrderByDescending(x => x.a.Length))
            s = Regex.Replace(s, @"\b" + Regex.Escape(alias) + @"\b", _ => { matches.Add(index); return " "; });
        if (Regex.IsMatch(s, @"драм.?н?.?б[еэ]йс|drum.?(&|and)?.?bass")) matches.Add(3);
        if (matches.Count > 1 || Regex.IsMatch(s, @"\b(фонк|phonk|drift|дрифт|рэп|хардстайл|hardstyle)\b") || matches.Count == 0 && Regex.IsMatch(s, @"\b(жанр|genre)\s*[:=]"))
            throw new ArgumentException("Уточните жанр в списке. Для фонка доступен Brazilian Phonk.");
        return matches.SingleOrDefault(-1);
    }
}

public partial class MainWindow
{
    readonly Dictionary<int, (int Gate, int Strength, string? File)> bassSettings = new();
    readonly Dictionary<int, (int Preset, string? Folder)> kits = new();
    readonly Dictionary<int, (int Depth, int Duck, int Speed)> synthSettings = new();
    readonly Dictionary<int, (int Mode, int Power, string? Profile)> drops36 = new();
    readonly Dictionary<int, (int Amount, int Kit)> sound37 = new();
    readonly Dictionary<int, (int Mode, int Width, int Space)> synth38 = new();
    readonly Dictionary<int, (int Power, int Glide, int Bend, string? Profile)> expr39 = new();
    static readonly string[] SynthModes = ["auto", "warm", "bright", "classic"];
    static readonly string[] KitIds = ["auto", "impact", "soft", "classic"];
    static readonly string[] DropModes = ["auto", "dialog", "pulse", "flight", "off"];
    static readonly string[] VoiceIds = ["", "wobble", "growl", "808", "reese", "sub", "fm"];
    string? trapModel;
    string? sampleModel;
    string? evolutionModel;
    int evolutionMode;
    string? punchModel;
    int bass50 = 85, drums50 = 88;
    string? grooveModel;
    int groove51 = 82, palette51 = 80;
    string? timbreModel;
    int timbre52 = 90;
    bool phrase52 = true;
    static readonly string[] Family53 = ["auto", "keys", "guitar", "bell", "strings"];
    string? designerModel, voicePreset;
    int designer53 = 78, instrument53, variation53;
    bool identity53 = true, phrasing54 = true;
    int labFamily;
    int realism55 = 72, density56 = 45, tension56 = 57;
    bool compose56 = true, transitions56 = true;
    string? harmonyModel;
    bool rhythm55 = true;
    string? realismModel;
    string? labModel;
    static readonly string[] LabFamilies = ["auto", "keys", "guitar", "bell", "strings", "flute"];
    internal static readonly (string Key, string Title, int Default)[] LabParams = [
        ("lab54","Доля синтеза",64),("morph54","Баланс A / B",42),("unison54","Унисон",27),("fm54","FM",18),
        ("speed54","Скорость LFO",38),("scan54","LFO → баланс",26),("vibrato54","LFO → высота",18),
        ("env54","Огибающая → B",65),("velocity54","Акцент → A",38)];
    int[] labValues = LabParams.Select(x => x.Default).ToArray();
    readonly Dictionary<int, int> trapInfluence = new();
    internal string[] GenerationArgs(Recipe r, string path)
    {
        string[] trapArgs = r.Genre >= 10 && trapModel != null ? ["--trap-model", trapModel] : [];
        if (r.Genre >= 10)
        {
            trapArgs = [.. trapArgs, "--evolution", new[] { "auto", "fast", "off" }[evolutionMode]];
            trapArgs = [.. trapArgs, "--bass50", bass50.ToString(), "--drums50", drums50.ToString()];
            trapArgs = [.. trapArgs, "--groove51", groove51.ToString(), "--palette51", palette51.ToString()];
            trapArgs = [.. trapArgs, "--timbre52", timbre52.ToString()];
            trapArgs = [.. trapArgs, "--designer53", designer53.ToString(), "--instrument53", Family53[instrument53], "--variation53", variation53.ToString()];
            trapArgs = [.. trapArgs, "--lab-family", LabFamilies[labFamily]];
            for (int i = 0; i < LabParams.Length; i++) trapArgs = [.. trapArgs, "--" + LabParams[i].Key, labValues[i].ToString()];
            trapArgs = [.. trapArgs, "--realism55", realism55.ToString()];
            if (!compose56) trapArgs = [.. trapArgs, "--no-composer56"];
            if (!transitions56) trapArgs = [.. trapArgs, "--no-transitions56"];
            trapArgs = [.. trapArgs, "--density56", density56.ToString(), "--tension56", tension56.ToString()];
            if (harmonyModel != null && compose56) trapArgs = [.. trapArgs, "--harmony-profile", harmonyModel];
            if (!rhythm55) trapArgs = [.. trapArgs, "--no-rhythm55"];
            if (realismModel != null && realism55 > 0 && labValues[0] > 0 && designer53 > 0) trapArgs = [.. trapArgs, "--realism-profile", realismModel];
            if (!phrasing54) trapArgs = [.. trapArgs, "--no-phrasing54"];
            if (labModel != null && labValues[0] > 0 && designer53 > 0) trapArgs = [.. trapArgs, "--lab-profile", labModel];
            if (!identity53) trapArgs = [.. trapArgs, "--no-identity53"];
            if (designerModel != null && designer53 > 0) trapArgs = [.. trapArgs, "--designer-profile", designerModel];
            if (voicePreset != null && designer53 > 0) trapArgs = [.. trapArgs, "--voice-preset", voicePreset];
            if (!phrase52) trapArgs = [.. trapArgs, "--no-phrase52"];
            if (timbreModel != null && timbre52 > 0) trapArgs = [.. trapArgs, "--timbre-profile", timbreModel];
            if (grooveModel != null && groove51 > 0) trapArgs = [.. trapArgs, "--groove-profile", grooveModel];
            if (punchModel != null && bass50 > 0) trapArgs = [.. trapArgs, "--punch-profile", punchModel];
            if (evolutionModel != null && evolutionMode != 2) trapArgs = [.. trapArgs, "--evolution-profile", evolutionModel];
        }
        if (!bassSettings.TryGetValue(r.Genre, out var x)) return [.. r.Arguments(path), .. trapArgs, .. ReferenceArgs()];
        string[] adapter = x.File == null || x.Strength == 0 ? [] : ["--genre-adapter", x.File, "--genre-strength", x.Strength.ToString()];
        var (preset, folder) = kits.GetValueOrDefault(r.Genre);
        string[] voice = preset == 0 ? [] : ["--bass-voice", VoiceIds[preset]];
        var (depth, duck, speed) = synthSettings.GetValueOrDefault(r.Genre, (100, 60, 0));
        string[] synth = ["--bass-depth", depth.ToString(), "--bass-duck", duck.ToString(), "--bass-lfo", speed.ToString()];
        string[] samples = folder == null ? [] : ["--kit-folder", folder];
        if (r.Genre >= 10 && sampleModel != null && sound37[r.Genre].Kit == 0) samples = [.. samples, "--sample-model", sampleModel];
        var (mode, power, profile) = drops36[r.Genre];
        string[] drop = ["--drop-mode", DropModes[mode], "--drop-strength", power.ToString()];
        if (profile != null && mode != 4 && power > 0) drop = [.. drop, "--drop-profile", profile];
        var (amount, kit) = sound37[r.Genre];
        var (color, width, space) = synth38[r.Genre];
        var art = expr39[r.Genre];
        string[] expression = ["--articulation", art.Power.ToString(), "--glide", art.Glide.ToString(), "--bend", art.Bend.ToString()];
        if (art.Profile != null && art.Power > 0) expression = [.. expression, "--expression-profile", art.Profile];
        return [.. r.Arguments(path), .. trapArgs, .. expression, "--trap-influence", trapInfluence.GetValueOrDefault(r.Genre, 65).ToString(), "--synth-mode", SynthModes[color], "--synth-width", width.ToString(), "--synth-space", space.ToString(), "--resynth", amount.ToString(), "--drum-kit", KitIds[kit], .. drop, "--bass-gate", x.Gate.ToString(), .. adapter, .. voice, .. synth, .. samples, .. ReferenceArgs()];
    }
    internal TabControl? SynthTabs;
    internal Window? BassWindow;
    internal async Task BassDesigner(int index)
    {
        if (index < 0 || BassWindow != null) return;
        string[] hints = ["Длинный саб и паузы перед ответом", "Короткие реплики и смена регистра", "Бас поддерживает синкопы бочки", "Повтор с перестановкой акцентов", "Общие атаки баса и аккордов", "Длинный 808, снейр на третью долю и триоли хай-хэта", "Редкие фразы, низкий 808 и длинные паузы", "Акцентная бочка, быстрые роллы и резкий лид", "Двойные удары, короткий бас и низкий рифф"];
        var dlg = BassWindow = new Window { Title = "Звук", Width = index >= 10 ? 740 : 612, Height = index >= 5 ? 684 : 560, MinHeight = 440, MinWidth = 556, WindowStartupLocation = WindowStartupLocation.CenterOwner };
        var (gate, strength, file) = bassSettings.GetValueOrDefault(index, (100, 75, (string?)null));
        var panel = new StackPanel { Spacing = 3, Margin = new(0, 0, 10, 0) };
        var (depth, duck, speed) = synthSettings.GetValueOrDefault(index, (100, 60, 0));
        panel.Children.Add(Line("*,Auto", Txt(Recipe.Labels[index], 23, Text, true), Txt("BASS DESIGNER    /    5.6", 13, Mint, true)));
        panel.Children.Add(Txt(index >= 5 ? hints[index - 5] : "Модуляция следует за ритмом баса и энергией секции.", 14, Muted));
        Slider ControlRow(string title, int min, int max, int value)
        {
            var slider = new Slider { Minimum = min, Maximum = max, Value = value, TickFrequency = 1, IsSnapToTickEnabled = true, Height = 30 };
            var label = Txt($"{value} %", 14, Mint, true);
            slider.ValueChanged += (_, _) => label.Text = $"{slider.Value:0} %";
            panel.Children.Add(Line("170,*,58", Txt(title, 14), slider, label));
            return slider;
        }
        var (color, width, space) = synth38.GetValueOrDefault(index, (0, 72, 32));
        var tones = List(["Авто · по партиям", "Тёплый", "Яркий", "Классика · 3.7"], color);
        var bassPanel = panel;
        panel = new StackPanel { Spacing = 12 };
        var synthPanel = panel;
        panel.Children.Add(Txt("Лид, пэд и стэбы", 23, Text, true));
        panel.Children.Add(Txt("Настройки действуют при создании нового проекта.", 14, Muted));
        panel.Children.Add(Line("170,*", Txt("Тембр", 14), tones));
        var influence = ControlRow("Влияние Trap", 0, 100, trapInfluence.GetValueOrDefault(index, 65));
        influence.IsEnabled = Recipe.Genres[index] != "trance";
        var spread = ControlRow("Стереоширина", 0, 100, width);
        var room = ControlRow("Реверберация", 0, 100, space);
        void EnableSpace() => spread.IsEnabled = room.IsEnabled = tones.SelectedIndex != 3;
        tones.SelectionChanged += (_, _) => EnableSpace(); EnableSpace();
        panel.Children.Add(Rule());
        panel.Children.Add(Txt("Как настроить отдельную партию", 16, Mint, true));
        panel.Children.Add(Txt("Откройте автоматизацию партии и нарисуйте кривую ширины", 14));
        panel.Children.Add(Txt("или реверберации. Оставьте инструмент «Авто».", 14));
        panel.Children.Add(Txt("Свой тембр", 16, Mint, true));
        panel.Children.Add(Txt("Добавьте профиль Trainer 5.6 в «Аудиореференсы».", 14));
        panel.Children.Add(Txt("Выберите «Весь трек» или «Атмосфера» и настройте «Звучание».", 14));
        var (artPower, glide, bend, personal) = expr39.GetValueOrDefault(index, (78, 65, 55, (string?)null));
        panel = new StackPanel { Spacing = 11 };
        var performance = panel;
        panel.Children.Add(Txt("Исполнение лида", 23, Text, true));
        panel.Children.Add(Txt("Для новых проектов с одноголосной мелодией и синтезатором «Авто».", 13, Muted));
        var expression = ControlRow("Артикуляция", 0, 100, artPower);
        var slide = ControlRow("Портаменто", 0, 100, glide);
        var pitch = ControlRow("Изгибы тона", 0, 100, bend);
        panel.Children.Add(Txt("Портаменто связывает соседние ноты. Изгибы меняют начало", 14));
        panel.Children.Add(Txt("и конец фразы. При артикуляции 0 % сохраняется исполнение 3.8.", 14));
        panel.Children.Add(Rule());
        var chosen = Txt(personal == null ? "Встроенная модель" : Path.GetFileName(personal), 13, Mint);
        async void ChooseExpression()
        {
            try
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Артикуляция из Trainer", AllowMultiple = false, FileTypeFilter = [new("Bard Expression") { Patterns = ["*.bardexpr"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                if (new FileInfo(path).Length > 65536) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.expression/1") throw new InvalidDataException();
                personal = path; chosen.Text = Path.GetFileName(path);
            }
            catch (Exception) { chosen.Text = "Проверьте файл .bardexpr"; }
        }
        panel.Children.Add(Line("Auto,Auto,*", Btn("Профиль лида", ChooseExpression), Btn("Сбросить", () => { personal = null; chosen.Text = "Встроенная модель"; }, "plain"), chosen));
        panel.Children.Add(Txt("Экспорт в MIDI", 16, Mint, true));
        panel.Children.Add(Txt("Для инструмента в DAW установите Pitch Bend ±2 полутона.", 14));
        panel.Children.Add(Txt("За динамику отвечают скорость атаки и контроллер CC11.", 14));
        void EnableExpression()
        {
            expression.IsEnabled = tones.SelectedIndex != 3;
            slide.IsEnabled = pitch.IsEnabled = expression.IsEnabled && expression.Value > 0;
        }
        expression.ValueChanged += (_, _) => EnableExpression();
        tones.SelectionChanged += (_, _) => EnableExpression(); EnableExpression();
        panel = bassPanel;
        var (preset, folder) = kits.GetValueOrDefault(index);
        var selector = List(["Авто · волновые таблицы и FM", "Wobble", "Growl", "808", "Reese", "Sub", "FM · яркий бас"], preset);
        panel.Children.Add(Line("170,*", Txt("Тембр баса", 14), selector));
        var (mode, power, profile) = drops36.GetValueOrDefault(index, (0, 75, (string?)null));
        var drop = List(["Авто · по жанру", "Диалог · вопрос и ответ", "Пульс · смена акцентов", "Полёт · длинные ноты", "Выключен"], mode);
        panel.Children.Add(Line("170,*", Txt("Характер дропа", 14), drop));
        var growth = ControlRow("Развитие дропа", 0, 100, power);
        var detail = Txt(profile == null ? "Встроенная модель" : Path.GetFileName(profile), 13, Mint);
        async void PickDrop()
        {
            try
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Модель дропа из Trainer", AllowMultiple = false, FileTypeFilter = [new("Bard Drop") { Patterns = ["*.barddrop"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                if (new FileInfo(path).Length > 65536) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.drop/1") throw new InvalidDataException();
                profile = path; detail.Text = Path.GetFileName(path);
            }
            catch (Exception) { detail.Text = "Проверьте файл .barddrop"; }
        }
        var files = Line("Auto,Auto,*", Btn("Модель дропа", PickDrop), Btn("Сбросить", () => { profile = null; detail.Text = "Встроенная модель"; }, "plain"), detail);
        panel.Children.Add(files);
        void EnableDrop() => growth.IsEnabled = files.IsEnabled = drop.SelectedIndex != 4 && (index >= 5 || drop.SelectedIndex != 0);
        drop.SelectionChanged += (_, _) => EnableDrop(); EnableDrop();
        var (blend, kit) = sound37.GetValueOrDefault(index, (78, 0));
        var spectral = ControlRow("Ресинтез баса", 0, 100, blend);
        var drums = List(["Авто · по жанру", "Ударные · плотные", "Ударные · мягкие", "Классика · 3.6"], kit);
        if (index >= 5 && index < 10) panel.Children.Add(Line("170,*", Txt("Ударные", 14), drums));
        var rates = new[] { 0, 1, 2, 4 };
        var lfo = List(["Авто · по секциям", "Четверти", "Восьмые", "Шестнадцатые"], Array.IndexOf(rates, speed));
        panel.Children.Add(Line("170,*", Txt("Частота LFO", 14), lfo));
        var mod = ControlRow("Модуляция", 0, 150, depth);
        void EnableMod() { spectral.IsEnabled = lfo.IsEnabled = mod.IsEnabled = selector.SelectedIndex is 0 or 6; }
        selector.SelectionChanged += (_, _) => EnableMod(); EnableMod();
        var pump = ControlRow("Сайдчейн", 0, 100, duck);

        var duration = ControlRow("Длина нот баса", 25, 200, gate);
        int optional = panel.Children.Count - 1;
        var amount = ControlRow("Влияние адаптера", 0, 100, strength);
        var note = Txt(file == null ? "Встроенный ритм" : Path.GetFileName(file), 13, Mint);
        amount.IsEnabled = file != null;
        async void Pick()
        {
            try
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Адаптер Bard Trainer", AllowMultiple = false, FileTypeFilter = [new("Bard Genre") { Patterns = ["*.bardgenre"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                if (new FileInfo(path).Length > 65536) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                var root = doc.RootElement;
                if (root.GetProperty("schema").GetString() != "bard.genre.rhythm/1" || root.GetProperty("genre").GetString() != Recipe.Genres[index] || root.GetProperty("grid").GetInt32() != 48) throw new InvalidDataException();
                file = path; amount.IsEnabled = true; note.Text = Path.GetFileName(path);
            }
            catch (Exception) { note.Text = "Файл повреждён или относится к другому жанру."; }
        }
        panel.Children.Add(Row(Btn("Загрузить адаптер", Pick), Btn("Отключить", () => { file = null; amount.IsEnabled = false; note.Text = "Встроенный ритм"; }, "plain")));
        panel.Children.Add(note);
        var selectedModel = trapModel;
        var selectedSamples = sampleModel;
        var evoPanel = new StackPanel { Spacing = 14 };
        var selectedDesigner = designerModel;
        var selectedVoice = voicePreset;
        var designerPanel = new StackPanel { Spacing = 12, Margin = new(0, 12, 8, 0) };
        panel = designerPanel;
        panel.Children.Add(Txt("Инструменты и жанр", 22, Text, true));
        var identity = new CheckBox { Content = "Жанровые приёмы в мелодии и аккордах", IsChecked = identity53 };
        panel.Children.Add(identity);
        var family = List(["Авто · по жанру", "Клавиши", "Гитара", "Колокола", "Струнные"], instrument53);
        var variation = List(["Основной", "Второй", "Третий", "Четвёртый"], variation53);
        panel.Children.Add(Line("170,*", Txt("Лид", 14), family));
        panel.Children.Add(Line("170,*", Txt("Вариант", 14), variation));
        var character = ControlRow("Доля инструмента", 0, 100, designer53);
        var profileNote = Txt(selectedDesigner == null ? "Встроенная сеть" : Path.GetFileName(selectedDesigner), 13, Mint);
        var voiceNote = Txt(selectedVoice == null ? "Пресет не выбран" : Path.GetFileName(selectedVoice), 13, Mint);
        async void Pick53(bool preset)
        {
            var status = preset ? voiceNote : profileNote;
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = preset ? "Пресет инструмента" : "Профиль Trainer", FileTypeFilter = [new("Bard") { Patterns = [preset ? "*.bardvoice" : "*.barddesigner"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 128000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != (preset ? "bard.voice/1" : "bard.designer/1")) throw new InvalidDataException();
                if (preset) selectedVoice = path; else selectedDesigner = path;
                status.Text = Path.GetFileName(path);
                if (character.Value == 0) character.Value = 78;
            }
            catch (Exception) { status.Text = "Проверьте файл инструмента."; }
        }
        panel.Children.Add(Row(Btn("Профиль Trainer", () => Pick53(false)), Btn("Встроенный", () => { selectedDesigner = null; profileNote.Text = "Встроенная сеть"; }, "plain")));
        panel.Children.Add(profileNote);
        panel.Children.Add(Row(Btn("Открыть пресет", () => Pick53(true)), Btn("Сбросить", () => { selectedVoice = null; voiceNote.Text = "Пресет не выбран"; }, "plain")));
        panel.Children.Add(voiceNote);
        panel.Children.Add(Txt("Пресет заменяет настройку своей партии. Синтезаторы → Авто · по партиям.", 14, Muted));
        panel.Children.Add(Txt("Доля инструмента управляет и слоем лаборатории.", 14, Mint));
        var labPanel = new StackPanel { Spacing = 9, Margin = new(0, 12, 8, 0) };
        panel = labPanel;
        var selectedLab = labModel;
        var labNote = Txt(selectedLab == null ? "Встроенная сеть" : Path.GetFileName(selectedLab), 13, Mint);
        labNote.TextTrimming = Avalonia.Media.TextTrimming.CharacterEllipsis;
        var shape = new CheckBox { Content = "Развивать фразу на протяжении восьми тактов", IsChecked = phrasing54 };
        panel.Children.Add(shape);
        var source = List(["Как у инструмента", "Клавиши", "Гитара", "Колокола", "Струнные", "Флейта"], labFamily);
        panel.Children.Add(Line("170,*", Txt("Спектр лида", 14), source));
        panel.Children.Add(Txt("A — атака, B — удержание. Синтезаторы → Авто · по партиям.", 14, Muted));
        var knobs = LabParams.Select((p, i) => ControlRow(p.Title, 0, 100, labValues[i])).ToArray();
        async void LoadLab()
        {
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль лаборатории", FileTypeFilter = [new("Bard") { Patterns = ["*.bardlab"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 128000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.lab/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                selectedLab = path; labNote.Text = Path.GetFileName(path);
                if (knobs[0].Value == 0) knobs[0].Value = 64;
                if (character.Value == 0) character.Value = 78;
            }
            catch (Exception) { labNote.Text = "Проверьте файл. Текущий профиль сохранён."; }
        }
        panel.Children.Add(Row(Btn("Загрузить профиль", LoadLab), Btn("Встроенный", () => { selectedLab = null; labNote.Text = "Встроенная сеть"; }, "plain")));
        panel.Children.Add(labNote);
        var playPanel = new StackPanel { Spacing = 14, Margin = new(0, 14, 8, 0) };
        panel = playPanel;
        panel.Children.Add(Txt("Ритм и исполнение", 22, Text, true));
        var cadence = new CheckBox { Content = "Упростить ритм и связать аккорды", IsChecked = rhythm55 };
        panel.Children.Add(cadence);
        panel.Children.Add(Txt("Меньше повторных атак, длиннее опорные ноты. Перед ответом", 14, Muted));
        panel.Children.Add(Txt("остаётся пауза. В «Тембрах» включите повтор мотива.", 14, Muted));
        var response = ControlRow("Характер игры", 0, 100, realism55);
        panel.Children.Add(Txt("Банк инструментов", 19, Text, true));
        var selectedPlay = realismModel;
        var playNote = Txt(selectedPlay == null ? "Встроенная модель" : Path.GetFileName(selectedPlay), 14, Mint);
        playNote.TextTrimming = Avalonia.Media.TextTrimming.CharacterEllipsis;
        async void LoadPlay()
        {
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Банк исполнения", FileTypeFilter = [new("Bard") { Patterns = ["*.bardplay"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 8000000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.realism/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                selectedPlay = path; playNote.Text = Path.GetFileName(path);
                if (response.Value == 0) response.Value = 72;
                if (knobs[0].Value == 0) knobs[0].Value = 64;
                if (character.Value == 0) character.Value = 78;
                tones.SelectedIndex = 0;
            }
            catch (Exception) { playNote.Text = "Проверьте файл. Текущий банк сохранён."; }
        }
        panel.Children.Add(Row(Btn("Открыть банк", LoadPlay), Btn("Встроенный", () => { selectedPlay = null; playNote.Text = "Встроенная модель"; }, "plain")));
        panel.Children.Add(playNote);
        panel.Children.Add(Txt("Trainer → Исполнение · мультисемплы. Проект сохранит записи", 14, Muted));
        panel.Children.Add(Txt("выбранных инструментов. Для синтеза включите лабораторию.", 14, Muted));
        panel.Children.Add(Txt("Для версии 5.4 отключите также сеть на вкладке «Гармония».", 14, Mint));
        var harmonyPanel = new StackPanel { Spacing = 12, Margin = new(0, 12, 8, 0) };
        panel = harmonyPanel;
        panel.Children.Add(Txt("Ритм и гармония", 22, Text, true));
        var useNet = new CheckBox { Content = "Подбирать ритм, длительности и аккорды", IsChecked = compose56 };
        var links = new CheckBox { Content = "Связывать секции короткими ответами и паузами", IsChecked = transitions56 };
        panel.Children.Add(useNet); panel.Children.Add(links);
        var density = ControlRow("Плотность нот", 0, 100, density56);
        var tension = ControlRow("Напряжение", 0, 100, tension56);
        panel.Children.Add(Txt("Меньше нот — длиннее паузы. С ростом напряжения чаще", 14, Muted));
        panel.Children.Add(Txt("появляются задержания и аккорды с ноной.", 14, Muted));
        var selectedHarmony = harmonyModel;
        var harmonyNote = Txt(selectedHarmony == null ? "Встроенная сеть" : Path.GetFileName(selectedHarmony), 14, Mint);
        harmonyNote.TextTrimming = Avalonia.Media.TextTrimming.CharacterEllipsis;
        async void LoadHarmony()
        {
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Ритм и гармония", FileTypeFilter = [new("Bard") { Patterns = ["*.bardharmony"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 128000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.harmony/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                selectedHarmony = path; harmonyNote.Text = Path.GetFileName(path); useNet.IsChecked = true;
            }
            catch (Exception) { harmonyNote.Text = "Проверьте файл. Текущий профиль сохранён."; }
        }
        panel.Children.Add(Row(Btn("Профиль MIDI", LoadHarmony), Btn("Встроенный", () => { selectedHarmony = null; harmonyNote.Text = "Встроенная сеть"; }, "plain")));
        panel.Children.Add(harmonyNote);
        panel.Children.Add(Txt("В «Тембрах» включите повтор мотива. Для сравнения с 5.5", 14, Muted));
        panel.Children.Add(Txt("отключите подбор ритма и создайте проект с тем же seed.", 14, Muted));
        var selectedTimbre = timbreModel;
        var timbrePanel = new StackPanel { Spacing = 14, Margin = new(0, 12, 8, 0) };
        panel = timbrePanel;
        panel.Children.Add(Txt("Мелодия и аккорды", 22, Text, true));
        var phrasing = new CheckBox { Content = "Повторять мотив и развивать гармонию", IsChecked = phrase52 };
        panel.Children.Add(phrasing);
        panel.Children.Add(Txt("Септаккорды звучат в Synth Stabs, верхний голос — в Inner Voice.", 14, Muted));
        panel.Children.Add(Txt("Нейросинтез", 22, Text, true));
        var morph = ControlRow("Влияние сети", 0, 100, timbre52);
        panel.Children.Add(Txt("В режиме «Авто · по партиям» сеть создаёт две волны для каждой партии.", 14, Muted));
        var timbreNote = Txt(selectedTimbre == null ? "Встроенный профиль тембров" : Path.GetFileName(selectedTimbre), 13, Mint);
        async void PickTimbre()
        {
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль тембров из Trainer", FileTypeFilter = [new("Bard Timbre") { Patterns = ["*.bardtimbre"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 96000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.timbre/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                selectedTimbre = path;
                timbreNote.Text = Path.GetFileName(path);
                if (morph.Value == 0) morph.Value = 90;
            }
            catch (Exception) { timbreNote.Text = "Проверьте профиль тембров."; }
        }
        panel.Children.Add(Row(Btn("Профиль тембров", PickTimbre), Btn("Встроенный", () => { selectedTimbre = null; timbreNote.Text = "Встроенный профиль тембров"; }, "plain")));
        panel.Children.Add(timbreNote);
        panel.Children.Add(Txt("В автоматизации доступны переход между волнами, расстройка и модуляция.", 14, Muted));
        panel.Children.Add(Txt("Для версии 5.1 снимите флажок и выставьте 0 %.", 14, Mint));
        var selectedGroove = grooveModel;
        var groovePanel = new StackPanel { Spacing = 14, Margin = new(0, 12, 8, 0) };
        panel = groovePanel;
        panel.Children.Add(Txt("Исполнение ударных", 22, Text, true));
        panel.Children.Add(Txt("Триольные роллы хэта, тихие удары малого и сдвиги по времени.", 14, Muted));
        var rhythm = ControlRow("Грув", 0, 100, groove51);
        var grooveNote = Txt(selectedGroove == null ? "Встроенный профиль грува" : Path.GetFileName(selectedGroove), 13, Mint);
        async void PickGroove()
        {
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль грува из Trainer", FileTypeFilter = [new("Bard Groove") { Patterns = ["*.bardgroove"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 64000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.groove/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                selectedGroove = path;
                grooveNote.Text = Path.GetFileName(path);
                if (rhythm.Value == 0) rhythm.Value = 82;
            }
            catch (Exception) { grooveNote.Text = "Проверьте профиль грува."; }
        }
        panel.Children.Add(Row(Btn("Профиль грува", PickGroove), Btn("Встроенный", () => { selectedGroove = null; grooveNote.Text = "Встроенный профиль грува"; }, "plain")));
        panel.Children.Add(grooveNote);
        panel.Children.Add(Txt("Генерация тембров", 22, Text, true));
        var palette = ControlRow("Характер тембра", 0, 100, palette51);
        panel.Children.Add(Txt("На вкладке «Синтезаторы» выберите «Авто · по партиям».", 14, Muted));
        panel.Children.Add(Txt("Для другого сочетания инструментов измените seed проекта.", 14, Muted));
        panel.Children.Add(Txt("Оба ползунка на нуле отключают грув и палитру 5.1.", 14, Mint));
        var selectedPunch = punchModel;
        var selectedEvolution = evolutionModel;
        panel = evoPanel;
        panel.Children.Add(Txt("Характер баса и ударных", 22, Text, true));
        var low = ControlRow("Бас · акценты", 0, 100, bass50);
        var hit = ControlRow("Ударные · атака", 0, 100, drums50);
        var punchNote = Txt(selectedPunch == null ? "Встроенный профиль баса" : Path.GetFileName(selectedPunch), 13, Mint);
        async void PickPunch()
        {
            var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль баса из Trainer", FileTypeFilter = [new("Bard Bass") { Patterns = ["*.bardpunch"] }] })).FirstOrDefault()?.TryGetLocalPath();
            if (path == null) return;
            try
            {
                if (new FileInfo(path).Length > 32000) throw new InvalidDataException();
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                if (doc.RootElement.GetProperty("schema").GetString() != "bard.punch/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                selectedPunch = path;
                punchNote.Text = Path.GetFileName(path);
                if (low.Value == 0) low.Value = 85;
            }
            catch (Exception) { punchNote.Text = "Проверьте профиль баса."; }
        }
        panel.Children.Add(Row(Btn("Профиль баса", PickPunch), Btn("Встроенный", () => { selectedPunch = null; punchNote.Text = "Встроенный профиль баса"; }, "plain")));
        panel.Children.Add(punchNote);
        panel = bassPanel;
        var evolution = List(["Авто · сравнить звук", "Быстро · только MIDI", "Выкл. · без развития"], evolutionMode);
        var samplePanel = new StackPanel { Spacing = 12, Margin = new(0, 14, 8, 0) };
        if (index >= 10)
        {
            var modelNote = Txt(selectedModel == null ? "Melody & Sound · 16 тактов" : Path.GetFileName(selectedModel), 13, Mint);
            async void PickTrap()
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Обученная сеть Trap", FileTypeFilter = [new("Bard Trap") { Patterns = ["*.bardtrap"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                try
                {
                    if (new FileInfo(path).Length > 3000000) throw new InvalidDataException();
                    using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                    var root = doc.RootElement;
                    bool valid = root.GetProperty("schema").GetString() switch
                    {
                        "bard.trap/1" => root.GetProperty("layers").GetArrayLength() == 3,
                        "bard.genre/2" or "bard.melody/1" => root.GetProperty("params").GetArrayLength() == 8,
                        _ => false
                    };
                    if (!valid) throw new InvalidDataException();
                    selectedModel = path; modelNote.Text = Path.GetFileName(path);
                }
                catch (Exception) { modelNote.Text = "Не удалось прочитать модель Trap."; }
            }
            panel.Children.Add(Row(Btn("Сеть Trap…", PickTrap), Btn("Встроенная", () => { selectedModel = null; modelNote.Text = "Melody & Sound · 16 тактов"; }, "plain")));
            panel.Children.Add(modelNote);
            evoPanel.Children.Add(Txt("Развитие аранжировки", 22, Text, true));
            evoPanel.Children.Add(Txt("Bard возвращает тему дропа и передаёт её между инструментами.", 14, Muted));
            evoPanel.Children.Add(Line("150,*", Txt("Развитие", 14), evolution));
            var evoNote = Txt(selectedEvolution == null ? "Встроенный профиль фраз" : Path.GetFileName(selectedEvolution), 13, Mint);
            async void PickEvolution()
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Развитие аранжировки", FileTypeFilter = [new("Bard Evolution") { Patterns = ["*.bardevo"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                try
                {
                    if (new FileInfo(path).Length > 100000) throw new InvalidDataException();
                    using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                    if (doc.RootElement.GetProperty("schema").GetString() != "bard.evolution/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                    selectedEvolution = path;
                    evoNote.Text = Path.GetFileName(path);
                    if (evolution.SelectedIndex == 2) evolution.SelectedIndex = 0;
                }
                catch (Exception) { evoNote.Text = "Проверьте профиль фраз."; }
            }
            evoPanel.Children.Add(Row(Btn("Профиль фраз", PickEvolution), Btn("Сбросить", () => { selectedEvolution = null; evoNote.Text = "Встроенный профиль фраз"; }, "plain")));
            evoPanel.Children.Add(evoNote);
            evoPanel.Children.Add(Txt("Авто сравнивает два варианта по MIDI и звучанию двух тактов дропа.", 14, Muted));
            evoPanel.Children.Add(Txt("Для экономии процессора выберите быстрый режим.", 14, Muted));
            samplePanel.Children.Add(Txt("Подбор ударных", 22, Text, true));
            samplePanel.Children.Add(Txt("Бочка, малый барабан, хэт и перкуссия для " + Recipe.Labels[index], 14, Muted));
            samplePanel.Children.Add(Line("150,*", Txt("Набор", 14), drums));
            samplePanel.Children.Add(Txt("Профиль Trainer", 16, Text, true));
            var sampleNote = Txt(selectedSamples == null ? "Встроенный профиль · 64 семпла" : Path.GetFileName(selectedSamples), 13, Mint);
            async void PickSamples()
            {
                var path = (await dlg.StorageProvider.OpenFilePickerAsync(new() { Title = "Профиль ударных Trainer", FileTypeFilter = [new("Bard Samples") { Patterns = ["*.bardsamples"] }] })).FirstOrDefault()?.TryGetLocalPath();
                if (path == null) return;
                try
                {
                    if (new FileInfo(path).Length > 100000) throw new InvalidDataException();
                    using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                    if (doc.RootElement.GetProperty("format").GetString() != "bard.samples/1" || doc.RootElement.GetProperty("weights").GetArrayLength() != 4) throw new InvalidDataException();
                    selectedSamples = path; sampleNote.Text = Path.GetFileName(path); drums.SelectedIndex = 0;
                }
                catch (Exception) { sampleNote.Text = "Проверьте профиль ударных."; }
            }
            samplePanel.Children.Add(Row(Btn("Профиль ударных", PickSamples), Btn("Сбросить профиль", () => { selectedSamples = null; sampleNote.Text = "Встроенный профиль · 64 семпла"; }, "plain")));
            samplePanel.Children.Add(sampleNote);
            samplePanel.Children.Add(Txt("Свои семплы", 16, Text, true));
            samplePanel.Children.Add(Txt("WAV · PCM 16 бит · до 2 секунд · до 256 файлов в папке", 13, Muted));
        }
        var location = Txt(folder == null ? "Встроенные ударные" : folder, 13, Mint);
        async void PickKit()
        {
            var path = (await dlg.StorageProvider.OpenFolderPickerAsync(new() { Title = "Ударные WAV · kick, snare, hat, perc", AllowMultiple = false })).FirstOrDefault()?.TryGetLocalPath();
            if (path != null) { folder = path; location.Text = path; }
        }
        var libraryPanel = index >= 10 ? samplePanel : panel;
        libraryPanel.Children.Add(Row(Btn("Папка WAV", PickKit), Btn("Встроенные", () => { folder = null; location.Text = "Встроенные ударные"; }, "plain")));
        location.TextTrimming = Avalonia.Media.TextTrimming.CharacterEllipsis;
        libraryPanel.Children.Add(location);
        samplePanel.Children.Add(Txt("В режиме «Авто» Bard определит роль по звуку и дополнит набор.", 13, Muted));
        samplePanel.Children.Add(Txt("Проект .bard сохранит выбранные удары внутри файла.", 13, Mint));

        if (index < 5) foreach (var child in panel.Children.Skip(optional)) child.IsVisible = false;

        var actions = Line("*,Auto,Auto", Txt(""), Btn("Отмена", () => dlg.Close(), "plain"), Btn("Применить", () => { if (index >= 10) { trapModel = selectedModel; sampleModel = selectedSamples; evolutionModel = selectedEvolution; evolutionMode = evolution.SelectedIndex; punchModel = selectedPunch; bass50 = (int)low.Value; drums50 = (int)hit.Value; grooveModel = selectedGroove; groove51 = (int)rhythm.Value; palette51 = (int)palette.Value; timbreModel = selectedTimbre; timbre52 = (int)morph.Value; phrase52 = phrasing.IsChecked == true; designerModel = selectedDesigner; voicePreset = selectedVoice; instrument53 = family.SelectedIndex; variation53 = variation.SelectedIndex; designer53 = (int)character.Value; identity53 = identity.IsChecked == true; phrasing54 = shape.IsChecked == true; labFamily = source.SelectedIndex; rhythm55 = cadence.IsChecked == true; compose56 = useNet.IsChecked == true; transitions56 = links.IsChecked == true; density56 = (int)density.Value; tension56 = (int)tension.Value; harmonyModel = selectedHarmony; realismModel = selectedPlay; realism55 = (int)response.Value; labModel = selectedLab; labValues = knobs.Select(k => (int)k.Value).ToArray(); } trapInfluence[index] = (int)influence.Value; expr39[index] = ((int)expression.Value, (int)slide.Value, (int)pitch.Value, personal); synth38[index] = (tones.SelectedIndex, (int)spread.Value, (int)room.Value); sound37[index] = ((int)spectral.Value, drums.SelectedIndex); drops36[index] = (drop.SelectedIndex, (int)growth.Value, profile); synthSettings[index] = ((int)mod.Value, (int)pump.Value, rates[lfo.SelectedIndex]); kits[index] = (selector.SelectedIndex, folder); bassSettings[index] = ((int)duration.Value, (int)amount.Value, file); dlg.Close(); }, "primary"));
        var tabs = new TabControl
        {
            ItemsSource = new TabItem[]{
            new(){Header="Бас и ударные",Content=new ScrollViewer{Content=bassPanel}},
            new(){Header="Синтезаторы",Content=new ScrollViewer{Content=synthPanel}},
            new(){Header="Исполнение",Content=new ScrollViewer{Content=performance}}
        },
            SelectedIndex = 0
        };
        if (index >= 10) tabs.ItemsSource = ((TabItem[])tabs.ItemsSource!).Append(new TabItem { Header = "Семплы", Content = new ScrollViewer { Content = samplePanel } }).Append(new TabItem { Header = "Развитие", Content = new ScrollViewer { Content = evoPanel } }).Append(new TabItem { Header = "Грув", Content = new ScrollViewer { Content = groovePanel } }).Append(new TabItem { Header = "Тембры", Content = new ScrollViewer { Content = timbrePanel } }).Append(new TabItem { Header = "Инструменты", Content = new ScrollViewer { Content = designerPanel } }).Append(new TabItem { Header = "Лаборатория", Content = new ScrollViewer { Content = labPanel } }).Append(new TabItem { Header = "Ритм и игра", Content = new ScrollViewer { Content = playPanel } }).Append(new TabItem { Header = "Гармония", Content = new ScrollViewer { Content = harmonyPanel } }).ToArray();
        SynthTabs = tabs;
        dlg.Content = PanelBox(Stack("*,44", tabs, actions), new(24, 14), Bg);
        try { await dlg.ShowDialog(this); } finally { SynthTabs = null; BassWindow = null; }
    }
}
