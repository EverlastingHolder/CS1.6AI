using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

internal static class FrameLauncher
{
    private const string EngineVersion = "VENGINE_HLDS_API_VERSION002";
    private const string LauncherVersion = "VENGINE_DEDICATEDEXPORTS_API_VERSION001";
    private const string FilesystemVersion = "VFileSystem009";
    private static IntPtr exportsObject;
    private static volatile bool stopping;

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr Factory([MarshalAs(UnmanagedType.LPStr)] string name, IntPtr status);

    [UnmanagedFunctionPointer(CallingConvention.ThisCall)]
    [return: MarshalAs(UnmanagedType.I1)]
    private delegate bool Initialize(IntPtr self, [MarshalAs(UnmanagedType.LPStr)] string directory,
        [MarshalAs(UnmanagedType.LPStr)] string commandLine, IntPtr launcherFactory, IntPtr filesystemFactory);

    [UnmanagedFunctionPointer(CallingConvention.ThisCall)]
    [return: MarshalAs(UnmanagedType.I1)]
    private delegate bool RunFrame(IntPtr self);

    [UnmanagedFunctionPointer(CallingConvention.ThisCall)]
    private delegate int Shutdown(IntPtr self);

    [UnmanagedFunctionPointer(CallingConvention.ThisCall)]
    private delegate void Mount(IntPtr self);

    [UnmanagedFunctionPointer(CallingConvention.ThisCall)]
    private delegate void Print(IntPtr self, [MarshalAs(UnmanagedType.LPStr)] string line);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr LoadLibraryEx(string path, IntPtr file, uint flags);

    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern IntPtr GetProcAddress(IntPtr module, [MarshalAs(UnmanagedType.LPStr)] string name);

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern void Sleep(uint milliseconds);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint timeBeginPeriod(uint milliseconds);

    [DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint timeEndPeriod(uint milliseconds);

    [DllImport("ws2_32.dll", ExactSpelling = true)]
    private static extern int WSAStartup(ushort version, byte[] data);

    [DllImport("ws2_32.dll", ExactSpelling = true)]
    private static extern int WSACleanup();

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateWaitableTimerEx(IntPtr attributes, string name, uint flags, uint access);

    [DllImport("kernel32.dll", ExactSpelling = true, SetLastError = true)]
    private static extern bool SetWaitableTimer(IntPtr timer, ref long due, int period, IntPtr callback, IntPtr arg, bool resume);

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern uint WaitForSingleObject(IntPtr handle, uint milliseconds);

    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern bool CloseHandle(IntPtr handle);

    private static IntPtr LoadModule(string filename)
    {
        var module = LoadLibraryEx(Path.GetFullPath(filename), IntPtr.Zero, 8);
        if (module == IntPtr.Zero)
            throw new InvalidOperationException("Cannot load " + filename + " (Win32 " + Marshal.GetLastWin32Error() + ")");
        return module;
    }

    private static IntPtr ReadFactory(IntPtr module)
    {
        var factory = GetProcAddress(module, "CreateInterface");
        if (factory == IntPtr.Zero)
            throw new InvalidOperationException("Module does not export CreateInterface.");
        return factory;
    }

    private static IntPtr RequireInterface(IntPtr factory, string version)
    {
        var call = (Factory)Marshal.GetDelegateForFunctionPointer(factory, typeof(Factory));
        var instance = call(version, IntPtr.Zero);
        if (instance == IntPtr.Zero)
            throw new InvalidOperationException("Missing interface " + version);
        return instance;
    }

    private static Delegate Method(IntPtr instance, int index, Type type)
    {
        var table = Marshal.ReadIntPtr(instance);
        return Marshal.GetDelegateForFunctionPointer(Marshal.ReadIntPtr(table, index * IntPtr.Size), type);
    }

    private static IntPtr CreateExports(string version, IntPtr status)
    {
        var supported = version == LauncherVersion;
        if (status != IntPtr.Zero)
            Marshal.WriteInt32(status, supported ? 0 : 1);
        return supported ? exportsObject : IntPtr.Zero;
    }

    private static int Main(string[] args)
    {
        int pauseUs;
        var configured = Environment.GetEnvironmentVariable("CS16_FRAME_PAUSE_US") ?? "1000";
        if (!int.TryParse(configured, NumberStyles.None, CultureInfo.InvariantCulture, out pauseUs) || pauseUs > 1000)
        {
            Console.Error.WriteLine("CS16_FRAME_PAUSE_US must be an integer in 0..1000.");
            return 2;
        }
        var traceShotClock = Environment.GetEnvironmentVariable("CS16_TRACE_SHOT_CLOCK") == "1";
        if (traceShotClock && !Stopwatch.IsHighResolution)
        {
            Console.Error.WriteLine("Shot clock tracing requires QueryPerformanceCounter.");
            return 2;
        }

        var timer = IntPtr.Zero;
        var timerResolution = timeBeginPeriod(1) == 0;
        var winsock = false;
        var table = IntPtr.Zero;
        try
        {
            if (pauseUs > 0 && pauseUs < 1000)
            {
                timer = CreateWaitableTimerEx(IntPtr.Zero, null, 2, 0x100002);
                if (timer == IntPtr.Zero)
                    throw new InvalidOperationException("Cannot create a high-resolution waitable timer.");
            }

            winsock = WSAStartup(0x0202, new byte[512]) == 0;
            if (!winsock)
                throw new InvalidOperationException("Cannot initialize Winsock.");

            if (File.Exists("steamclient.dll"))
                LoadModule("steamclient.dll");
            var engine = RequireInterface(ReadFactory(LoadModule("swds.dll")), EngineVersion);
            var filesystemFactory = ReadFactory(LoadModule("FileSystem_Stdio.dll"));
            var filesystem = RequireInterface(filesystemFactory, FilesystemVersion);
            ((Mount)Method(filesystem, 1, typeof(Mount)))(filesystem);

            // The x86 Microsoft ABI reserves slot 0 for the virtual destructor.
            var frameThread = Thread.CurrentThread.ManagedThreadId;
            long frameStartQpc = 0;
            Print print = (self, text) =>
            {
                if (traceShotClock && (text.StartsWith("BRIDGE_DUEL_START ", StringComparison.Ordinal)
                    || text.StartsWith("BRIDGE_DUEL_SHOT ", StringComparison.Ordinal)
                    || text.StartsWith("BRIDGE_DUEL_WEAPON_READY ", StringComparison.Ordinal)
                    || text.StartsWith("BRIDGE_VISION_INPUT_EDGE ", StringComparison.Ordinal)
                    || text.StartsWith("BRIDGE_DUEL_RESULT ", StringComparison.Ordinal)))
                {
                    var printQpc = Stopwatch.GetTimestamp();
                    var frameQpc = Thread.CurrentThread.ManagedThreadId == frameThread ? frameStartQpc : 0;
                    var content = text.TrimEnd('\r', '\n');
                    text = content + " qpc_frame_start=" + frameQpc.ToString(CultureInfo.InvariantCulture)
                        + " qpc_observed=" + printQpc.ToString(CultureInfo.InvariantCulture)
                        + text.Substring(content.Length);
                }
                Console.Write(text);
            };
            Factory factory = CreateExports;
            table = Marshal.AllocHGlobal(2 * IntPtr.Size);
            Marshal.WriteIntPtr(table, IntPtr.Size, Marshal.GetFunctionPointerForDelegate(print));
            exportsObject = Marshal.AllocHGlobal(IntPtr.Size);
            Marshal.WriteIntPtr(exportsObject, table);

            var initialize = (Initialize)Method(engine, 1, typeof(Initialize));
            var shutdown = (Shutdown)Method(engine, 2, typeof(Shutdown));
            var runFrame = (RunFrame)Method(engine, 3, typeof(RunFrame));
            var commandLine = String.Join(" ", args) + " -steam";
            if (!initialize(engine, Environment.CurrentDirectory, commandLine,
                    Marshal.GetFunctionPointerForDelegate(factory), filesystemFactory))
                throw new InvalidOperationException("The dedicated engine failed to initialize.");

            Console.CancelKeyPress += (sender, eventArgs) => { eventArgs.Cancel = true; stopping = true; };
            Console.WriteLine("FRAME_LAUNCHER pause_us=" + pauseUs);
            if (traceShotClock)
                Console.WriteLine("FRAME_LAUNCHER shot_clock=qpc frequency="
                    + Stopwatch.Frequency.ToString(CultureInfo.InvariantCulture));
            try
            {
                while (!stopping)
                {
                    if (pauseUs == 1000)
                        Sleep(1);
                    else if (timer != IntPtr.Zero)
                    {
                        long due = -10L * pauseUs;
                        if (!SetWaitableTimer(timer, ref due, 0, IntPtr.Zero, IntPtr.Zero, false)
                            || WaitForSingleObject(timer, uint.MaxValue) != 0)
                            throw new InvalidOperationException("Waiting for the next frame failed.");
                    }

                    if (traceShotClock)
                        frameStartQpc = Stopwatch.GetTimestamp();
                    var running = runFrame(engine);
                    frameStartQpc = 0;
                    if (!running)
                        break;
                }
            }
            finally
            {
                shutdown(engine);
                GC.KeepAlive(factory);
                GC.KeepAlive(print);
            }
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine(exception.Message);
            return 1;
        }
        finally
        {
            if (exportsObject != IntPtr.Zero)
                Marshal.FreeHGlobal(exportsObject);
            if (table != IntPtr.Zero)
                Marshal.FreeHGlobal(table);
            if (timer != IntPtr.Zero)
                CloseHandle(timer);
            if (winsock)
                WSACleanup();
            if (timerResolution)
                timeEndPeriod(1);
        }
    }
}
