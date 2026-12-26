using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Markup.Xaml;
using Avalonia.Headless;
using Avalonia.Threading;
using Avalonia.Interactivity;
namespace BardStudio;

public partial class App : Application
{
    public override void Initialize()
    {
        AvaloniaXamlLoader.Load(this);
        Avalonia.Input.InputElement.KeyDownEvent.AddClassHandler<Avalonia.Controls.Window>((window, e) =>
        {
            if (e.Key != Avalonia.Input.Key.F1 || e.Handled) return;
            e.Handled = true;
            ShowHelp(window);
        }, Avalonia.Interactivity.RoutingStrategies.Tunnel);
    }
    internal static void ShowHelp(Avalonia.Controls.Window window) => new MainWindow.HelpCenter(window).ShowDialog(window);
    internal static string HelpPath()
    {
        var path = Path.Combine(Backend.Root, "Manuals", "Bard-Studio-RU.pdf");
        return File.Exists(path) ? path : Path.Combine(Backend.Root, "output", "pdf", "Bard-Studio-RU.pdf");
    }
    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime d) d.MainWindow = new MainWindow();
        base.OnFrameworkInitializationCompleted();
    }
}
static class Program
{
    [STAThread]
    static void Main(string[] args)
    {
        var builder = AppBuilder.Configure<App>().WithInterFont();
        if (args.Contains("--check"))
        {
            Directory.CreateDirectory("runs");
            builder.UseSkia().UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
            var w = new MainWindow(); w.Show();
            foreach (var (width, height) in new[] { (1376, 872), (1070, 700) })
            {
                w.Width = width; w.Height = height;
                Dispatcher.UIThread.RunJobs();
                using var image = w.CaptureRenderedFrame()!;
                image.Save($"runs/studio-{width}.png", new Avalonia.Media.Imaging.PngBitmapEncoderOptions());
            }
            w.Width = 1376; w.Height = 872; Dispatcher.UIThread.RunJobs(); using var frame = w.CaptureRenderedFrame(); StudioCheck.Run(w, args.Contains("--generate")); w.Close();
        }
        else builder.UsePlatformDetect().StartWithClassicDesktopLifetime(args);
    }
}


