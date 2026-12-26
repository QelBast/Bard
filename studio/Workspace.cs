using System.Text.Json;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Layout;
using static BardStudio.Palette;

namespace BardStudio;

internal record LayoutOptions(bool Right = false, bool Hidden = false, bool Reversed = false, bool Locked = false, int Width = 294, int Split = 0, string Profile = "auto", int CacheMb = 512);
public partial class MainWindow
{
    internal LayoutOptions layoutOptions = new();
    Grid dock = null!;
    Control sidebar = null!, editorHost = null!;
    Border sideGrip = null!, heightGrip = null!;
    readonly Button layers = new() { Content = "Слои", Padding = new(9, 4), VerticalAlignment = VerticalAlignment.Center };
    readonly Button layoutMenu = new() { Content = "Панели", Padding = new(9, 3), VerticalAlignment = VerticalAlignment.Center };
    string WorkspacePath => Path.Combine(UserHome, "workspace.json");
    Border Grip(bool horizontal)
    {
        var handle = new Border { Background = Ink("#01343A3F"), Cursor = new Cursor(horizontal ? StandardCursorType.SizeWestEast : StandardCursorType.SizeNorthSouth) };
        if (horizontal) handle.Width = 6; else handle.Height = 6;
        handle.PointerEntered += (_, _) => handle.Background = Ink("#8873E6CB");
        handle.PointerExited += (_, _) => handle.Background = Ink("#01343A3F");
        Point? start = null; double initial = 0;
        handle.PointerPressed += (_, e) =>
        {
            start = e.GetPosition(this);
            initial = horizontal ? sidebar.Bounds.Width : arrangement.Bounds.Height;
            e.Pointer.Capture(handle); e.Handled = true;
        };
        handle.PointerMoved += (_, e) =>
        {
            if (start is not { } origin) return;
            var delta = e.GetPosition(this) - origin;
            layoutOptions = horizontal ? layoutOptions with { Width = (int)Math.Clamp(initial + delta.X * (layoutOptions.Right ? -1 : 1), 294, 440) } :
                layoutOptions with { Split = (int)Math.Clamp(initial + delta.Y * (layoutOptions.Reversed ? -1 : 1), 120, 800) };
            ApplyDock();
        };
        handle.PointerCaptureLost += (_, _) => { start = null; SaveLayout(); };
        handle.PointerReleased += (_, e) => e.Pointer.Capture(null);
        return handle;
    }
    void SaveLayout()
    {
        try
        {
            Directory.CreateDirectory(UserHome);
            var tmp = WorkspacePath + Guid.NewGuid() + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(layoutOptions));
            File.Move(tmp, WorkspacePath, true);
        }
        catch (Exception e) { Message("Раскладка действует до закрытия. " + e.Message); }
    }
    internal void Arrange(LayoutOptions opts)
    {
        layoutOptions = opts;
        ApplyDock(); SaveLayout();
    }
    Grid BuildDock(Control side)
    {
        try { if (File.Exists(WorkspacePath)) layoutOptions = JsonSerializer.Deserialize<LayoutOptions>(File.ReadAllText(WorkspacePath)) ?? new(); }
        catch (Exception) { layoutOptions = new(); }
        sidebar = side;
        dock = Line("294,*", side, workspace);
        dock.ColumnSpacing = 0;
        sideGrip = Grip(true); heightGrip = Grip(false);
        dock.Children.Add(sideGrip); workspace.Children.Add(heightGrip);
        layoutMenu.Click += (_, _) => LayoutMenu();
        layers.Click += (_, _) => LayerMenu();
        SizeChanged += (_, _) => ApplyDock();
        ApplyDock(); return dock;
    }
    void ApplyDock()
    {
        var o = layoutOptions;
        Backend.Cpu = Adaptive.Resolve(o.Profile);
        timer.Interval = TimeSpan.FromMilliseconds(Backend.Cpu == "eco" ? 33 : Backend.Cpu == "fast" ? 12 : 18);
        int col = o.Right ? 1 : 0;
        sidebar.IsVisible = !o.Hidden;
        Grid.SetColumn(sidebar, col); Grid.SetColumn(sideGrip, col); Grid.SetColumn(workspace, 1 - col);
        dock.ColumnDefinitions[col].Width = new GridLength(o.Hidden ? 0 : Math.Clamp(o.Width, 294, Math.Clamp(Width - 770, 294, 440)));
        dock.ColumnDefinitions[1 - col].Width = GridLength.Star;
        sideGrip.HorizontalAlignment = o.Right ? HorizontalAlignment.Left : HorizontalAlignment.Right;
        sideGrip.IsVisible = !o.Locked && !o.Hidden;
        Grid.SetRow(arrangement, o.Reversed ? 2 : 1);
        Grid.SetRow(editorHost, o.Reversed ? 1 : 2);
        Grid.SetRow(heightGrip, o.Reversed ? 2 : 1);
        heightGrip.VerticalAlignment = o.Reversed ? VerticalAlignment.Top : VerticalAlignment.Bottom;
        heightGrip.IsVisible = !o.Locked;
        if (session.Song != null) ResizePanels();
    }
    void ResizePanels()
    {
        var o = layoutOptions;
        int count = session.Song.Tracks.Count - 1;
        var size = o.Split > 0 ? new GridLength(Math.Clamp(o.Split, 120, Math.Max(120, Height - 385))) :
            count < 6 ? new GridLength(68 + count * 31) : new GridLength(1.1, GridUnitType.Star);
        workspace.RowDefinitions[o.Reversed ? 2 : 1].Height = size;
        workspace.RowDefinitions[o.Reversed ? 1 : 2].Height = GridLength.Star;
    }
    static MenuItem ActionItem(string label, Action action, bool enabled = true)
    {
        var row = new MenuItem { Header = label, IsEnabled = enabled };
        row.Click += (_, _) => action(); return row;
    }
    void LayoutMenu()
    {
        var o = layoutOptions;
        var menu = new ContextMenu
        {
            ItemsSource = new[]{
            ActionItem(o.Locked?"Открепить панели":"Закрепить панели",()=>Arrange(o with{Locked=!o.Locked})),
            ActionItem(o.Right?"Параметры слева":"Параметры справа",()=>Arrange(o with{Right=!o.Right,Hidden=false}),!o.Locked),
            ActionItem(o.Hidden?"Показать параметры":"Скрыть параметры",()=>Arrange(o with{Hidden=!o.Hidden}),!o.Locked),
            ActionItem(o.Reversed?"Аранжировка сверху":"Редактор сверху",()=>Arrange(o with{Reversed=!o.Reversed}),!o.Locked),
            ActionItem("Сбросить раскладку",()=>Arrange(new(Profile:o.Profile, CacheMb:o.CacheMb))),
            ActionItem("Модели и производительность",()=>_=ModelDialog())
        }
        };
        menu.Open(layoutMenu);
    }
    void LayerMenu()
    {
        var menu = new ContextMenu();
        var rows = new List<MenuItem>{
            ActionItem("Показать все",()=>{piano.Layers.UnionWith(Enumerable.Range(1,session.Song.Tracks.Count-1));Refresh();}),
            ActionItem("Только активная",()=>{piano.Layers.Clear();Refresh();})};
        for (int i = 1; i < session.Song.Tracks.Count; i++)
        {
            int id = i;
            var item = ActionItem((id == session.Index ? "●  " : piano.Layers.Contains(id) ? "✓  " : "     ") + Ru(session.Song.Tracks[id].Name), () =>
            {
                if (!piano.Layers.Add(id)) piano.Layers.Remove(id); Refresh();
            }, i != session.Index);
            item.Foreground = Ink(Hue(id)); rows.Add(item);
        }
        menu.ItemsSource = rows; menu.Open(layers);
    }
}
